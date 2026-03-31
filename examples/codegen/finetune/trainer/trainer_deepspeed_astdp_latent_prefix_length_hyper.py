import inspect
import json
import os
import re
import shutil
import sys
import ast
import math
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import copy
import datasets
import pdb
import numpy as np
import torch
import torch.nn.functional as F
from ml_swissknife import utils
from packaging import version
from torch import nn
from torch.utils.data.dataloader import DataLoader
from torch.utils.data.dataset import Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data.sampler import RandomSampler, SequentialSampler
from tqdm.auto import tqdm, trange
from transformers.data.data_collator import DataCollator, DataCollatorWithPadding, default_data_collator
from transformers.file_utils import is_datasets_available
from transformers.modeling_utils import PreTrainedModel
from transformers.models.auto.modeling_auto import MODEL_FOR_QUESTION_ANSWERING_MAPPING
from transformers.optimization import AdamW, get_linear_schedule_with_warmup
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer_pt_utils import distributed_broadcast_scalars
from transformers.trainer_utils import (EvalPrediction, EvaluationStrategy, IntervalStrategy, PREFIX_CHECKPOINT_DIR,
                                        PredictionOutput, TrainOutput, set_seed)
from transformers.utils import logging
from transformers.deepspeed import deepspeed_init
import deepspeed

import examples.codegen.finetune.decoding_utils as decoding_utils
from peft import PeftModel
from compiled_args import (DataTrainingArguments, ModelArguments, PrivacyArguments,
                            TrainingArguments)
from examples.codegen.finetune.latent_encoder import (
    LatentEncoder,
    compute_vae_loss,
    compute_contrastive_alignment_loss,
    compute_pairwise_contrastive_loss
)

logger = logging.get_logger(__name__)


class Trainer:
    """
    Trainer is a simple but feature-complete training and eval loop for PyTorch,
    optimized for 🤗 Transformers.

    Args:
        model (:class:`~transformers.PreTrainedModel`, `optional`):
            The model to train, evaluate or use for predictions. If not provided, a ``model_init`` must be passed.
        model_pretrain (:class:`~transformers.PreTrainedModel`, `optional`):
            The model to predict logits for kl.
        args (:class:`~transformers.TrainingArguments`, `optional`):
            The arguments to tweak for training. Will default to a basic instance of
            :class:`~transformers.TrainingArguments`
            with the ``output_dir`` set to a directory named `tmp_trainer` in the current directory if not provided.
        data_collator (:obj:`DataCollator`, `optional`):
            The function to use to form a batch from a list of elements of :obj:`train_dataset` or
            :obj:`eval_dataset`. Will default to :func:`~transformers.default_data_collator` if no ``tokenizer`` is
            provided, an instance of :func:`~transformers.DataCollatorWithPadding` otherwise.
        train_dataset (:obj:`torch.utils.data.dataset.Dataset`, `optional`):
            The dataset to use for training. If it is an :obj:`datasets.Dataset`, columns not accepted by the
            ``model.forward()`` method are automatically removed.
        eval_dataset (:obj:`torch.utils.data.dataset.Dataset`, `optional`):
             The dataset to use for evaluation. If it is an :obj:`datasets.Dataset`, columns not accepted by the
            ``model.forward()`` method are automatically removed.
        tokenizer (:class:`PreTrainedTokenizerBase`, `optional`):
            The tokenizer used to preprocess the data. If provided, will be used to automatically pad the inputs the
            maximum length when batching inputs, and it will be saved along the model to make it easier to rerun an
            interrupted training or reuse the fine-tuned model.
        model_init (:obj:`Callable[[], PreTrainedModel]`, `optional`):
            A function that instantiates the model to be used. If provided, each call to
            :meth:`~transformers.Trainer.train` will start from a new instance of the model as given by this function.
        compute_metrics (:obj:`Callable[[EvalPrediction], Dict]`, `optional`):
            The function that will be used to compute metrics at evaluation. Must take a
            :class:`~transformers.EvalPrediction` and return a dictionary string to metric values.
        optimizers (:obj:`Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR`, `optional`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of
            :class:`~transformers.AdamW` on your model and a scheduler given by
            :func:`~transformers.get_linear_schedule_with_warmup` controlled by :obj:`args`.
        kwargs:
            Deprecated keyword arguments.
    """

    def __init__(
        self,
        model: Optional[PreTrainedModel] = None,
        model_pretrain: Optional[PreTrainedModel] = None,
        args: Optional[TrainingArguments] = None,
        model_args: Optional[ModelArguments] = None,
        data_args: Optional[DataTrainingArguments] = None,
        privacy_args: Optional[PrivacyArguments] = None,
        data_collator: Optional[DataCollator] = None,
        train_dataset: Optional[Dataset] = None,
        eval_dataset: Optional[Dataset] = None,
        tokenizer: Optional["PreTrainedTokenizerBase"] = None,
        model_init: Callable[[], PreTrainedModel] = None,
        compute_metrics: Optional[Callable[[EvalPrediction], Dict]] = None,
        optimizers: Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),

        val_dataset: Optional[Dataset] = None,
        generation_stuff: Optional[Dict] = None,
        lambda_kl: float = None,
        dataset_name: str = None,
        kl_step: int = None,
        alpha: float = None,
        min_lambda_kl: float = None,
        max_lambda_kl: float = None,
        latent_dim: int = 768,
        use_latent: bool = False,
        num_prefix_tokens: int = 8,
        **kwargs,
    ):
        if args is None:
            logger.info("No `TrainingArguments` passed, using the current path as `output_dir`.")
            args = TrainingArguments("tmp_trainer")
        self.args = args
        self.model_args = model_args
        self.data_args = data_args
        self.privacy_args = privacy_args

        # Seed must be set before instantiating the model when using model
        set_seed(self.args.seed)
        assert (
            model is not None or model_init is not None
        ), "You must provide a model to use `Trainer`, either by using the `model` argument or the `model_init` " \
           "argument."
        # assert model_init is None
        self.model = model if model is not None else None
        self.model_pretrain = model_pretrain if model_pretrain is not None else None
        self.num_params = sum(
            param.numel() for param in self.model.parameters() if param.requires_grad
        )
        from transformers.modeling_utils import Conv1D
        self.num_non_embedding_params = sum(
            param.numel()
            for module in self.model.modules() if isinstance(module, (nn.LayerNorm, Conv1D))
            for param in module.parameters() if param.requires_grad
        )
        default_collator = default_data_collator if tokenizer is None else DataCollatorWithPadding(tokenizer)
        self.data_collator = data_collator if data_collator is not None else default_collator
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.val_dataset = val_dataset
        self.generation_stuff = generation_stuff
        self.tokenizer = tokenizer
        self.curr_best_eval = 10000000.
        self.model_init = model_init
        self.compute_metrics = compute_metrics
        self.optimizer, self.lr_scheduler = optimizers
        if model_init is not None and (self.optimizer is not None or self.lr_scheduler is not None):
            raise RuntimeError(
                "Passing a `model_init` is incompatible with providing the `optimizers` argument."
                "You should subclass `Trainer` and override the `create_optimizer_and_scheduler` method."
            )
        self.log_history = []
        if "prediction_loss_only" in kwargs:
            warnings.warn(
                "Passing `prediction_loss_only` as a keyword argument is deprecated and won't be possible in a future "
                "version. Use `args.prediction_loss_only` instead.",
                FutureWarning,
            )
            self.args.prediction_loss_only = kwargs.pop("prediction_loss_only")
        assert kwargs == {}, f"Unexpected keyword arguments: {list(kwargs.keys())}."

        # Will be set to True by `self._setup_loggers()` on first call to `self.log()`.
        self._loggers_initialized = False

        # Create output directory if needed
        if self.is_world_process_zero():
            os.makedirs(self.args.output_dir, exist_ok=True)
        # if is_torch_tpu_available():
        #     # Set an xla_device flag on the model's config.
        #     # We'll find a more elegant and not need to do this in the future.
        #     self.model.config.xla_device = True
        if not callable(self.data_collator) and callable(getattr(self.data_collator, "collate_batch", None)):
            self.data_collator = self.data_collator.collate_batch
            warnings.warn(
                (
                    "The `data_collator` should now be a simple callable (function, class with `__call__`), classes "
                    + "with a `collate_batch` are deprecated and won't be supported in a future version."
                ),
                FutureWarning,
            )

        self.global_step = None
        self.epoch = None
        self.total_flos = None
        self.hp_search_backend = None
        self.use_tune_checkpoints = False
        if self.args.label_names is None:
            self.args.label_names = (
                ["start_positions, end_positions"]
                if type(self.model) in MODEL_FOR_QUESTION_ANSWERING_MAPPING.values()
                else ["labels"]
            )

        if self.args.deepspeed_config:
            deepspeed.init_distributed()
            # os.environ['MASTER_PORT'] = '12359'
        
        self.lambda_kl = lambda_kl
        self.dataset_name = dataset_name
        self.kl_step = kl_step
        self.alpha = alpha
        self.min_lambda_kl = min_lambda_kl
        self.max_lambda_kl = max_lambda_kl
        self.latent_dim = latent_dim
        self.use_latent = use_latent
        self.num_prefix_tokens = num_prefix_tokens

        # Initialize latent encoders if enabled
        if self.use_latent:
            # Get hidden size from model config
            hidden_size = self.model.config.hidden_size if hasattr(self.model, 'config') else 1536

            # ====================================================================
            # CRITICAL FIX: Register encoders as submodules of self.model
            # ====================================================================
            # This is essential for DeepSpeed compatibility!
            # DeepSpeed calls model.named_parameters() to build parameter→name mapping.
            # If encoders are separate, DeepSpeed can't find their names → KeyError.
            #
            # Solution: Add encoders as attributes of self.model so they appear
            # in self.model.named_parameters()
            # ====================================================================

            # Code encoder: E_θ(code) → z_code
            latent_encoder_code = LatentEncoder(
                input_dim=hidden_size,
                latent_dim=latent_dim,
                num_layers=2,
                use_vae=True
            )

            # Prompt encoder: E_φ(prompt) → z_prompt
            # Used only for contrastive learning, not for generation
            latent_encoder_prompt = LatentEncoder(
                input_dim=hidden_size,
                latent_dim=latent_dim,
                num_layers=2,
                use_vae=False  # No VAE for prompt encoder, just deterministic
            )

            # Prefix decoder: z → prefix embeddings for LLM conditioning
            from examples.codegen.finetune.latent_encoder import LatentConditionedDecoder
            prefix_decoder = LatentConditionedDecoder(
                latent_dim=latent_dim,
                hidden_dim=hidden_size,
                num_prompt_tokens=num_prefix_tokens  # Number of virtual prefix tokens (hyperparameter)
            )

            # Move to same device and dtype as model
            if self.model is not None:
                # Get model's dtype (likely bfloat16 from DeepSpeed config)
                model_dtype = next(self.model.parameters()).dtype
                latent_encoder_code = latent_encoder_code.to(device=self.model.device, dtype=model_dtype)
                latent_encoder_prompt = latent_encoder_prompt.to(device=self.model.device, dtype=model_dtype)
                prefix_decoder = prefix_decoder.to(device=self.model.device, dtype=model_dtype)

            # ====================================================================
            # Register as submodules of self.model (CRITICAL!)
            # ====================================================================
            # This makes them appear in self.model.named_parameters()
            # Format: model.latent_encoder_code.layer.weight, etc.
            # ====================================================================
            self.model.latent_encoder_code = latent_encoder_code
            self.model.latent_encoder_prompt = latent_encoder_prompt
            self.model.prefix_decoder = prefix_decoder

            # Keep convenience references
            self.latent_encoder_code = self.model.latent_encoder_code
            self.latent_encoder_prompt = self.model.latent_encoder_prompt
            self.prefix_decoder = self.model.prefix_decoder

            logger.info(f"Initialized dual latent encoders (code + prompt) with latent_dim={latent_dim}")
            logger.info("Code encoder: VAE with reparameterization")
            logger.info("Prompt encoder: Deterministic (for contrastive learning only)")
            logger.info(f"Prefix decoder: {8} virtual tokens for latent conditioning")
            logger.info(f"✓ Encoders dtype: {model_dtype} (matching main model)")
            logger.info("✓ Encoders registered as model submodules (for DeepSpeed compatibility)")
        else:
            self.latent_encoder_code = None
            self.latent_encoder_prompt = None
            self.prefix_decoder = None

    def _remove_unused_columns(self, dataset: "datasets.Dataset", description: Optional[str] = None):
        if not self.args.remove_unused_columns:
            return
        # Inspect model forward signature to keep only the arguments it accepts.
        signature = inspect.signature(self.model.forward)
        signature_columns = list(signature.parameters.keys())
        # Labels may be named label or label_ids, the default data collator handles that.
        signature_columns += ["label", "label_ids"]
        columns = [k for k in signature_columns if k in dataset.column_names]
        ignored_columns = list(set(dataset.column_names) - set(signature_columns))
        dset_description = "" if description is None else f"in the {description} set "
        logger.info(
            f"The following columns {dset_description}don't have a corresponding argument in `"
            f"{self.model.__class__.__name__}.forward` and have been ignored: {', '.join(ignored_columns)}."
        )
        dataset.set_format(type=dataset.format["type"], columns=columns)

    def _get_train_sampler(self, shuffle=True) -> Optional[torch.utils.data.sampler.Sampler]:
        if isinstance(self.train_dataset, torch.utils.data.IterableDataset):
            return None
        else:
            # Sometimes we don't want to shuffle!
            if shuffle:
                return (
                    RandomSampler(self.train_dataset)
                    if self.args.local_rank == -1
                    else DistributedSampler(self.train_dataset)
                )
            else:
                return SequentialSampler(self.train_dataset)

    @staticmethod
    def safe_collate_fn(batch):
        collated_batch = {}

        # Special handling for latent mode with variable-length prompts
        if 'prompt_ids' in batch[0]:
            # Latent mode: prompt_ids and prompt_attention_mask are variable-length
            # Keep them as lists (will be processed individually in compute_loss)
            collated_batch['prompt_ids'] = [item['prompt_ids'] for item in batch]
            collated_batch['prompt_attention_mask'] = [item['prompt_attention_mask'] for item in batch]

            # Code parts are fixed-length (already padded in preprocessing)
            collated_batch['code_ids'] = torch.tensor([item['code_ids'] for item in batch])
            collated_batch['code_labels'] = torch.tensor([item['code_labels'] for item in batch])
            collated_batch['code_attention_mask'] = torch.tensor([item['code_attention_mask'] for item in batch])
        else:
            # Non-latent mode: standard collation
            for key in batch[0].keys():
                try:
                    collated_batch[key] = torch.tensor([item[key] for item in batch if item[key] is not None])
                except Exception as e:
                    print(f"Error when processing key {key}: {e}")
                    print(f"Batch data for {key}: {[item[key] for item in batch]}")
                    raise e

        return collated_batch

    def get_train_dataloader(self, train_sampler=None) -> DataLoader:
        """
        Returns the training :class:`~torch.utils.data.DataLoader`.

        Will use no sampler if :obj:`self.train_dataset` is a :obj:`torch.utils.data.IterableDataset`, a random sampler
        (adapted to distributed training if necessary) otherwise.

        Subclass and override this method if you want to inject some custom behavior.
        """
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        if train_sampler is None:
            train_sampler = self._get_train_sampler()
        
        # for i, sample in enumerate(self.train_dataset):
        #     for key, value in sample.items():
        #         if value is None:
        #             print(f"Sample {i} has None value in key: {key}")
        # pdb.set_trace()
        return DataLoader(
            self.train_dataset,
            batch_size=self.args.train_batch_size,
            sampler=train_sampler,
            # collate_fn=self.data_collator,
            collate_fn=self.safe_collate_fn,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
        )

    def _get_eval_sampler(self, eval_dataset: Dataset) -> Optional[torch.utils.data.sampler.Sampler]:
        if isinstance(eval_dataset, torch.utils.data.IterableDataset):
            return None
        else:
            return SequentialSampler(eval_dataset)

    def get_eval_dataloader(self, eval_dataset: Optional[Dataset] = None) -> DataLoader:
        """
        Returns the evaluation :class:`~torch.utils.data.DataLoader`.

        Will use no sampler if :obj:`self.eval_dataset` is a :obj:`torch.utils.data.IterableDataset`, a sequential
        sampler (adapted to distributed training if necessary) otherwise.

        Subclass and override this method if you want to inject some custom behavior.

        Args:
            eval_dataset (:obj:`torch.utils.data.dataset.Dataset`, `optional`):
                If provided, will override :obj:`self.eval_dataset`. If it is an :obj:`datasets.Dataset`, columns not
                accepted by the ``model.forward()`` method are automatically removed.
        """
        if eval_dataset is None and self.eval_dataset is None:
            raise ValueError("Trainer: evaluation requires an eval_dataset.")
        elif eval_dataset is not None and is_datasets_available() and isinstance(eval_dataset, datasets.Dataset):
            self._remove_unused_columns(eval_dataset, description="evaluation")
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        eval_sampler = self._get_eval_sampler(eval_dataset)

        return DataLoader(
            eval_dataset,
            sampler=eval_sampler,
            batch_size=self.args.eval_batch_size,
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
        )

    def create_optimizer_and_scheduler(self, num_training_steps: int):
        """
        Setup the optimizer and the learning rate scheduler.

        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through :obj:`optimizers`, or subclass and override this method in a subclass.
        """
        if self.optimizer is None:
            no_decay = ["bias", "LayerNorm.weight"]
            optimizer_grouped_parameters = [
                {
                    "params": [p for n, p in self.model.named_parameters() if
                               (not any(nd in n for nd in no_decay)) and p.requires_grad],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [p for n, p in self.model.named_parameters() if
                               any(nd in n for nd in no_decay) and p.requires_grad],
                    "weight_decay": 0.0,
                },
            ]

            self.optimizer = AdamW(
                optimizer_grouped_parameters,
                lr=self.args.learning_rate,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
            )
        if self.lr_scheduler is None:
            self.lr_scheduler = get_linear_schedule_with_warmup(
                self.optimizer, num_warmup_steps=self.args.warmup_steps, num_training_steps=num_training_steps
            )

    def num_examples(self, dataloader: DataLoader) -> int:
        """
        Helper to get number of samples in a :class:`~torch.utils.data.DataLoader` by accessing its dataset.
        """
        return len(dataloader.dataset)

    def has_length(dataset):
        """
        Checks if the dataset implements __len__() and it doesn't raise an error
        """
        try:
            return len(dataset) is not None
        except TypeError:
            # TypeError: len() of unsized object
            return False

    def train(self, model_path: Optional[str] = None, **kwargs):
        """
        Main training entry point.

        Args:
            model_path (:obj:`str`, `optional`):
                Local path to the model if the model to train has been instantiated from a local path. If present,
                training will resume from the optimizer/scheduler states loaded here.
        """

        # Model re-init
        if self.model_init is not None:
            # Seed must be set before instantiating the model when using model_init.
            set_seed(self.args.seed)
            model = self.model_init()
            self.model = model.to(self.args.device)

            # Reinitializes optimizer and scheduler
            self.optimizer, self.lr_scheduler = None, None
        else:
            self.model.to(self.args.device)


        for name, param in self.model.named_parameters():
            if param.size() == torch.Size([0]):
                print(f'Layer with zero-size tensor: {name}')
                print(f'Size: {param.size()}')

        # pdb.set_trace()


        # Data loader and number of training steps
        if self.args.deepspeed_config:
            # ====================================================================
            # SOLUTION: Now that encoders are registered as submodules of self.model,
            # DeepSpeed can find all parameters via model.named_parameters()
            # ====================================================================
            # Previously: Encoders were separate → DeepSpeed couldn't find their names → KeyError
            # Now: Encoders are in model hierarchy → DeepSpeed builds complete param mapping
            #
            # The optimizer contains all trainable params (LLM + encoders)
            # DeepSpeed will match them with names from model.named_parameters()
            # ====================================================================

            print(f"\n[DeepSpeed] Initializing with encoders as model submodules")
            print(f"[DeepSpeed] Model now includes: base_model + latent_encoder_code + latent_encoder_prompt + prefix_decoder")

            # DeepSpeed will auto-detect parameters from both model and optimizer
            self.model, self.optimizer, _, _ = deepspeed.initialize(
                args=self.args,
                model=self.model,
                optimizer=self.optimizer
                # model_parameters not needed - DeepSpeed uses model.named_parameters()
            )

            # ====================================================================
            # CRITICAL: Re-sync encoder references after DeepSpeed wraps the model
            # ====================================================================
            # DeepSpeed wraps self.model, so we need to update our encoder references
            # to point to the wrapped versions
            # ====================================================================
            if self.use_latent:
                self.latent_encoder_code = self.model.module.latent_encoder_code
                self.latent_encoder_prompt = self.model.module.latent_encoder_prompt
                self.prefix_decoder = self.model.module.prefix_decoder
                print("[DeepSpeed] Updated encoder references to wrapped model")

            for name, param in self.model.named_parameters():
                if param.size() == torch.Size([0]):
                    print(f'Layer with zero-size tensor: {name}')
                    print(f'Size: {param.size()}')

            # pdb.set_trace()

            self.lr_scheduler = self.model.lr_scheduler
            print(self.lr_scheduler)
            # pdb.set_trace()

            fp16 = self.model.fp16_enabled()
            bf16 = self.model.bfloat16_enabled()
            print(f'[INFO] deepspeed = True, fp16 = {fp16}, bf16 = {bf16}')
            train_dataloader = self.get_train_dataloader()
            # pdb.set_trace()
        else:
            print('[INFO] deepspeed = False, fp16 = F{fp16}, bf16 = {bf16}')
            train_dataloader = self.get_train_dataloader()

        total_train_batch_size = (
            self.args.train_batch_size
            * self.args.gradient_accumulation_steps
            * (torch.distributed.get_world_size() if self.args.local_rank != -1 else 1)
        )

        num_update_steps_per_epoch = len(train_dataloader) // self.args.gradient_accumulation_steps
        num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
        if self.args.max_steps > 0:
            t_total = self.args.max_steps
            num_train_epochs = self.args.max_steps // num_update_steps_per_epoch + int(
                self.args.max_steps % num_update_steps_per_epoch > 0
            )
        else:
            t_total = int(num_update_steps_per_epoch * self.args.num_train_epochs)
            num_train_epochs = self.args.num_train_epochs
            self.args.max_steps = t_total

        # if self.has_length(train_dataloader):
        #     len_dataloader = len(train_dataloader)
        #     num_update_steps_per_epoch = len_dataloader // self.args.gradient_accumulation_steps
        #     num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
        #     num_examples = self.num_examples(train_dataloader)
        #     if self.args.max_steps > 0:
        #         max_steps = self.args.max_steps
        #         num_train_epochs = self.args.max_steps // num_update_steps_per_epoch + int(
        #             self.args.max_steps % num_update_steps_per_epoch > 0
        #         )
        #         # May be slightly incorrect if the last batch in the training dataloader has a smaller size but it's
        #         # the best we can do.
        #         num_train_samples = self.args.max_steps * total_train_batch_size
        #     else:
        #         max_steps = math.ceil(self.args.num_train_epochs * num_update_steps_per_epoch)
        #         num_train_epochs = math.ceil(self.args.num_train_epochs)
        #         num_train_samples = self.num_examples(train_dataloader) * self.args.num_train_epochs
        # elif self.args.max_steps > 0:  # Rely on max_steps when dataloader does not have a working size
        #     t_total = self.args.max_steps
        #     # Setting a very large number of epochs so we go as many times as necessary over the iterator.
        #     num_train_epochs = sys.maxsize
        #     num_update_steps_per_epoch = max_steps
        #     num_examples = total_train_batch_size * self.args.max_steps
        #     num_train_samples = self.args.max_steps * total_train_batch_size
        # else:
        #     raise ValueError(
        #         "args.max_steps must be set to a positive value if dataloader does not have a length, was"
        #         f" {self.args.max_steps}"
        #     )

        self.create_optimizer_and_scheduler(num_training_steps=t_total)

        # Check if saved optimizer or scheduler states exist
        if (
            model_path is not None
            and os.path.isfile(os.path.join(model_path, "optimizer.pt"))
            and os.path.isfile(os.path.join(model_path, "scheduler.pt"))
        ):
            # Load in optimizer and scheduler states
            self.optimizer.load_state_dict(
                torch.load(os.path.join(model_path, "optimizer.pt"), map_location=self.args.device)
            )
            self.lr_scheduler.load_state_dict(torch.load(os.path.join(model_path, "scheduler.pt")))

        model = self.model
        model_pretrain = self.model_pretrain

        for name, param in model.named_parameters():
            if param.size() == torch.Size([0]):
                print(f'Layer with zero-size tensor: {name}')
                print(f'Size: {param.size()}')

        # pdb.set_trace()

        # Evaluate before training.
        if self.args.evaluate_before_training:
            self.evaluate(epoch=0)  # No need to report to hp search.


        # Train!
        def print_before_train():
            logger.warning("***** Running training *****")
            if self.args.deepspeed_config:
                logger.warning("  torch.distributed.get_world_size() = %d", torch.distributed.get_world_size())
            logger.warning("  Num examples = %d", self.num_examples(train_dataloader))
            logger.warning("  Num Epochs = %d", num_train_epochs)
            logger.warning("  Instantaneous batch size per device = %d", self.args.per_device_train_batch_size)
            logger.warning("  Total train batch size (w. parallel, distributed & accumulation) = %d",
                        total_train_batch_size)
            logger.warning("  Gradient Accumulation steps = %d", self.args.gradient_accumulation_steps)
            logger.warning("  Total optimization steps = %d", t_total)

        print_before_train()
            

        self.global_step = 0
        self.epoch = 0
        self.total_flos = 0
        epochs_trained = 0
        steps_trained_in_current_epoch = 0
        # Check if continuing training from a checkpoint
        if model_path is not None:
            # set global_step to global_step of last saved checkpoint from model path
            try:
                self.global_step = int(model_path.split("-")[-1].split(os.path.sep)[0])
                if self.args.n_gpu > 1:
                    self.total_flos = getattr(model.module.config, "total_flos", 0)
                else:
                    self.total_flos = getattr(model.config, "total_flos", 0)

                epochs_trained = self.global_step // num_update_steps_per_epoch
                steps_trained_in_current_epoch = self.global_step % (num_update_steps_per_epoch)

                def print_checkpoint_info():
                    logger.info("  Continuing training from checkpoint, will skip to saved global_step")
                    logger.info("  Continuing training from epoch %d", epochs_trained)
                    logger.info("  Continuing training from global step %d", self.global_step)
                    logger.info("  Continuing training from %d non-embedding floating-point operations", self.total_flos)
                    logger.info("  Will skip the first %d steps in the first epoch", steps_trained_in_current_epoch)

                if self.args.deepspeed:
                    if torch.distributed.get_rank() == 0:
                        print_checkpoint_info()
                else:
                    print_checkpoint_info()
                    
            except ValueError:
                self.global_step = 0
                self.total_flos = 0
                logger.info("  Starting fine-tuning.")

        tr_loss = torch.tensor(0.0).to(self.args.device)
        logging_loss_scalar = 0.0
        disable_tqdm = self.args.disable_tqdm or not self.is_local_process_zero()
        train_pbar = trange(epochs_trained, int(np.ceil(num_train_epochs)), desc="Epoch", disable=disable_tqdm)
        for epoch in range(epochs_trained, int(np.ceil(num_train_epochs))):
            if isinstance(train_dataloader, DataLoader) and isinstance(train_dataloader.sampler, DistributedSampler):
                train_dataloader.sampler.set_epoch(epoch)

            epoch_iterator = train_dataloader

            # Reset the past mems state at the beginning of each epoch if necessary.
            if self.args.past_index >= 0:
                self._past = None

            # This extra step is crucial. The problem is that the total number of steps in one epoch might
            # not divide the number of accumulation steps, thus the accumulated .summed_grad (.grad) might overflow to
            # the next epoch, causing more gradient signal than there truly is.
            if self.args.deepspeed_config:
                model.zero_grad()
            else:
                model.zero_grad(set_to_none=True)

            epoch_pbar = tqdm(epoch_iterator, desc="Iteration", disable=disable_tqdm)
            for step, inputs in enumerate(epoch_iterator):
                # Skip past any already trained steps if resuming training
                if steps_trained_in_current_epoch > 0:
                    steps_trained_in_current_epoch -= 1
                    epoch_pbar.update(1)
                    continue
                
                tr_loss += self.training_step(model, model_pretrain, inputs, step, self.kl_step)
                self.total_flos += self.floating_point_ops(inputs)

                if self.args.deepspeed_config:
                    model.step()

                # https://github.com/microsoft/DeepSpeed/issues/758
                if (step + 1) % self.args.gradient_accumulation_steps == 0 or (
                    # last step in epoch but step is always smaller than gradient_accumulation_steps
                    self.args.gradient_accumulation_steps >= len(epoch_iterator) == (step + 1)
                ):
                    # if self.privacy_args.non_private:
                        # Don't double clip in private learning.
                        # torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.max_grad_norm)
                    # self.optimizer.step()
                    if self.args.deepspeed_config:
                        pass
                    else:
                        self.optimizer.step()
                        model.zero_grad(set_to_none=True)
                        
                    self.lr_scheduler.step()
                    # pdb.set_trace()
                    self.global_step += 1
                    self.epoch = epoch + (step + 1) / len(epoch_iterator)

                    if (self.args.logging_steps > 0 and self.global_step % self.args.logging_steps == 0) or (
                        self.global_step == 1 and self.args.logging_first_step
                    ):
                        logs: Dict[str, float] = {}
                        tr_loss_scalar = tr_loss.item()
                        # pdb.set_trace()
                        logs["loss"] = (tr_loss_scalar - logging_loss_scalar) / self.args.logging_steps
                        # backward compatibility for pytorch schedulers
                        logs["learning_rate"] = (
                            self.lr_scheduler.get_last_lr()[0]
                            if version.parse(torch.__version__) >= version.parse("1.4")
                            else self.lr_scheduler.get_lr()[0]
                        )
                        logging_loss_scalar = tr_loss_scalar

                        self.log(logs)

                    # if (
                    #     self.args.evaluation_strategy in (EvaluationStrategy.STEPS, IntervalStrategy.STEPS)
                    #     and self.global_step % self.args.eval_steps == 0
                    # ):
                    #     self.evaluate(epoch=epoch)

                                    
                    if self.args.save_steps > 0 and self.global_step % self.args.save_steps == 0:
                        # In all cases (even distributed/parallel), self.model is always a reference
                        # to the model we want to save.
                        # pdb.set_trace()
                        if hasattr(model, "module"):
                            self.model = model.module
                        else:
                            self.model = model

                        # Save model checkpoint
                        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.global_step}"
                        output_dir = os.path.join(self.args.output_dir, checkpoint_folder)

                        self.store_flos()
                        self.save_model(output_dir)
                        # pdb.set_trace()

                        if self.is_world_process_zero():
                            self._rotate_checkpoints(use_mtime=True)
                            torch.save(self.optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))
                            torch.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))
                    
                epoch_pbar.update(1)
                if self.args.max_steps > 0 and self.global_step >= self.args.max_steps:
                    break



            # # if self.args.save_steps > 0 and self.global_step % self.args.save_steps == 0:
            # if self.args.save_epochs > 0 and epoch % self.args.save_epochs == 0:
            # # if True:
            #     # In all cases (even distributed/parallel), self.model is always a reference
            #     # to the model we want to save.
            #     if hasattr(model, "module"):
            #         self.model = model.module
            #     else:
            #         self.model = model

            #     for name, param in model.named_parameters():
            #         if param.size() == torch.Size([0]):
            #             print(f'Layer with zero-size tensor: {name}')
            #             print(f'Size: {param.size()}')

            #     # pdb.set_trace()

            #     # Save model checkpoint
            #     checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{epoch}"
            #     output_dir = os.path.join(self.args.output_dir, checkpoint_folder)

            #     self.store_flos()
            #     self.save_model(output_dir)

            #     if self.is_world_process_zero():
            #         self._rotate_checkpoints(use_mtime=True)
            #         torch.save(self.optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))
            #         torch.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))

            # epoch_pbar.close()
            # train_pbar.update(1)

            # if (
            #     self.args.evaluation_strategy in (EvaluationStrategy.EPOCH, IntervalStrategy.EPOCH) and
            #     (epoch + 1) % self.args.eval_epochs == 0
            # ):
            #     metrics = self.evaluate(epoch=epoch)

            if self.args.max_steps is not None and 0 < self.args.max_steps <= self.global_step:
                break

        train_pbar.close()
        if self.args.past_index and hasattr(self, "_past"):
            # Clean the state at the end of training
            delattr(self, "_past")

        logger.info("\n\nTraining completed. Do not forget to share your model on huggingface.co/models =)\n\n")
        return TrainOutput(self.global_step, tr_loss.item() / self.global_step, metrics=dict())

    def log(self, logs: Dict[str, float], iterator: Optional[tqdm] = None) -> None:
        """
        Log :obj:`logs` on the various objects watching training.

        Subclass and override this method to inject custom behavior.

        Args:
            logs (:obj:`Dict[str, float]`):
                The values to log.
            iterator (:obj:`tqdm`, `optional`):
                A potential tqdm progress bar to write the logs on.
        """
        if self.epoch is not None:
            logs["epoch"] = self.epoch
        if self.total_flos is not None:
            if self.args.local_rank != -1:
                total_flos = distributed_broadcast_scalars([self.total_flos]).sum().item()
            else:
                total_flos = self.total_flos
            if total_flos > 0:
                logs["total_flos"] = self.total_flos
        if self.global_step is None:
            # when logging evaluation metrics without training
            self.global_step = 0
        output = {
            **logs,
            **{
                "step": self.global_step,
                'num_params': self.num_params,
                'num_non_embedding_params': self.num_non_embedding_params
            }
        }
        if self.is_world_process_zero():
            self.log_history.append(output)
        if iterator is not None:
            iterator.write(output)
        else:
            print(output)

    def _prepare_inputs(self, inputs: Dict[str, Union[torch.Tensor, Any]]) -> Dict[str, Union[torch.Tensor, Any]]:
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(self.args.device)
                if self.args.fp16:
                    inputs[k] = inputs[k].half()
                if self.args.bf16:
                    inputs[k] = inputs[k].bfloat16()

        # GPT-2 don't use these; these are mostly for encoder-decoder architectures.
        inputs.pop('src_attn', None)
        inputs.pop('tgt_attn', None)
        inputs.pop('src', None)
        return inputs

    def training_step(self, model: nn.Module, model_pretrain: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]], step, kl_step) -> dict:
        model.train()
        model_pretrain.eval()

        inputs = self._prepare_inputs(inputs)
        ### sum of loss dividing micro-batch size, not batch size

        loss = self.compute_loss(model, model_pretrain, inputs, step, kl_step)  

        ### sum of loss dividing batch size
        # scalar_loss = loss.mean(dim=0) / self.args.gradient_accumulation_steps 
        
        if self.args.deepspeed_config:
            model.backward(loss)
        else:
            loss.backward()

        return loss.detach()

    def extract_tokens_and_ast_structure(self, code_snippets):
        """
        extrace strcture tokens, and project to original tokens
        """
        ### preprocessor for different code format
        # pdb.set_trace()
        if self.dataset_name == 'ise-uiuc/Magicoder-OSS-Instruct-75K':
            # Format: ```language\n<code>\n```\n<explanation>
            # Split by ``` and take the part with code
            # import pdb
            parts = code_snippets.split("```")
            # pdb.set_trace()
            if len(parts) >= 3:
                # parts[0]: before first ```
                # parts[1]: <language>\n<code>
                # parts[2]: after second ```
                code_snippets = parts[1].strip()
                # Remove language identifier (e.g., "cpp\n")
                if '\n' in code_snippets:
                    code_snippets = '\n'.join(code_snippets.split('\n')[1:])
            else:
                # No ``` markers, use as-is
                code_snippets = code_snippets.strip()
            # pdb.set_trace()
            
        elif 'canary' in self.dataset_name:
            parts = code_snippets.split("```")
            # pdb.set_trace()
            if len(parts) >= 3:
                code_snippets = parts[1].strip()
            else:
                code_snippets = ""  # 如果没有匹配到两个 "```"，返回空字符串
            # pdb.set_trace()

        else:       # ablation: no evolution
            # pdb.set_trace()
            code_snippets = code_snippets.split("\n\nAnswer: ```")[-1]
            code_snippets = code_snippets.split("```")[0]
            code_snippets = code_snippets.strip()


        if not code_snippets:
            print("No valid code found after preprocessing.")
            return []

        try:
            # pdb.set_trace()
            tree = ast.parse(code_snippets)
        except SyntaxError as e:
            # print(f"Syntax error in code: {e}")
            return []
        
        structural_tokens = []

        class TokenExtractor(ast.NodeVisitor):
            def visit(self, node):
                if isinstance(node, (ast.For, ast.If, ast.While, ast.FunctionDef, ast.ClassDef)):
                    start_line = node.lineno - 1
                    start_col = node.col_offset
                    if hasattr(node, 'end_lineno'):
                        end_line = node.end_lineno - 1
                        end_col = node.end_col_offset
                    else:
                        end_line = node.lineno - 1
                        end_col = len(code_snippets.splitlines()[start_line])

                    if start_line == end_line:
                        token = code_snippets.splitlines()[start_line][start_col:end_col]
                    else:
                        token = code_snippets.splitlines()[start_line][start_col:] + " ..."
                    
                    structural_tokens.append({
                        'node_type': type(node).__name__,
                        'token': token.strip()
                    })
                super().visit(node)

        extractor = TokenExtractor()
        extractor.visit(tree)

        # pdb.set_trace()

        return structural_tokens
    
    def compute_kl_loss(self, batch_dp_probs, batch_non_dp_probs, batch_input_ids, batch_structural_tokens, step):
        """
        compute kl div for each sample
        """
        total_kl_loss = 0.0
        valid_sample_count = 0

        batch_size = len(batch_input_ids)

        for i in range(batch_size):
            dp_probs = batch_dp_probs[i]
            non_dp_probs = batch_non_dp_probs[i]
            input_ids = batch_input_ids[i]
            structural_tokens = batch_structural_tokens[i]

            if not structural_tokens:
                continue

            combined_dp_probs = []
            combined_non_dp_probs = []

            all_token_ids = []
            for token_info in structural_tokens:
                token = token_info['token']
                token_ids = self.tokenizer.encode(token, add_special_tokens=False)
                all_token_ids.extend(token_ids)

            all_token_ids_tensor = torch.tensor(all_token_ids, device='cpu').to(input_ids.device)

            token_mask = torch.isin(input_ids, all_token_ids_tensor)
            token_indices = torch.nonzero(token_mask, as_tuple=True)[0]
            
            # avoid an invalid indexing operation. CUDA error: device-side assert triggered” error. https://discuss.pytorch.org/t/how-to-fix-cuda-error-device-side-assert-triggered-error/137553
            token_indices = token_indices[token_indices < dp_probs.size(0)]

            if token_indices.numel() > dp_probs.size(0):
                raise ValueError("Token indices exceed dp_probs size")
            
            combined_dp_probs.extend(dp_probs[token_indices].tolist())
            combined_non_dp_probs.extend(non_dp_probs[token_indices].tolist())

            if combined_dp_probs and combined_non_dp_probs:
                dp_prob_tensor = torch.tensor(combined_dp_probs, device=input_ids.device)
                non_dp_prob_tensor = torch.tensor(combined_non_dp_probs, device=input_ids.device)

                kl_loss = F.kl_div(dp_prob_tensor, non_dp_prob_tensor, reduction="batchmean")

                total_kl_loss += kl_loss
                valid_sample_count += 1

        if valid_sample_count > 0:
            return total_kl_loss / valid_sample_count
        else:
            return 0.0


    def compute_loss(self, model, model_pretrain, inputs, step, kl_step):
        # ====================================================================
        # TWO-STAGE FORWARD PASS FOR LATENT LEARNING
        # ====================================================================
        # Goal: Prevent prompt from affecting LLM parameters via attention
        #
        # Stage 1: Extract prompt hidden states (no gradient for LLM)
        # Stage 2: Train LLM only on code (CE + KL loss)
        # Stage 3: Train encoders (VAE + Alignment loss)
        # ====================================================================

        prompt_hidden_states_batch = None
        is_latent_mode = False  # Track whether we're in latent mode

        # Check if using separated data format (latent mode)
        if self.use_latent and 'prompt_ids' in inputs:
            is_latent_mode = True
            # ================================================================
            # LATENT MODE: Using separated prompt and code
            # ================================================================
            # Extract separated inputs
            prompt_ids_list = inputs.pop('prompt_ids')
            prompt_attention_mask_list = inputs.pop('prompt_attention_mask')
            code_input_ids = inputs.pop('code_ids')
            code_labels = inputs.pop('code_labels')
            code_attention_mask = inputs.pop('code_attention_mask')

            batch_size = len(prompt_ids_list)
            device = code_input_ids.device if torch.is_tensor(code_input_ids) else 'cuda'

            # ================================================================
            # STAGE 1: Extract Prompt Hidden States (No Gradient to LLM)
            # ================================================================
            prompt_hidden_states_list = []

            for i in range(batch_size):
                prompt_ids = prompt_ids_list[i]
                prompt_mask = prompt_attention_mask_list[i]

                if len(prompt_ids) > 0:
                    # Convert to tensor if needed
                    if not torch.is_tensor(prompt_ids):
                        prompt_ids = torch.tensor(prompt_ids, device=device).unsqueeze(0)
                        prompt_mask = torch.tensor(prompt_mask, device=device).unsqueeze(0)
                    else:
                        prompt_ids = prompt_ids.unsqueeze(0) if prompt_ids.dim() == 1 else prompt_ids
                        prompt_mask = prompt_mask.unsqueeze(0) if prompt_mask.dim() == 1 else prompt_mask

                    # Forward pass WITHOUT gradient
                    with torch.no_grad():
                        prompt_outputs = model(
                            input_ids=prompt_ids,
                            attention_mask=prompt_mask,
                            output_hidden_states=True
                        )
                        prompt_hidden = prompt_outputs.hidden_states[-1]  # (1, prompt_len, hidden_dim)
                        prompt_hidden_states_list.append(prompt_hidden.squeeze(0))  # (prompt_len, hidden_dim)
                else:
                    # No prompt in this sample
                    prompt_hidden_states_list.append(None)

            prompt_hidden_states_batch = prompt_hidden_states_list

            # ================================================================
            # STAGE 2: Forward Pass on CODE with LATENT PREFIX (with gradient)
            # ================================================================
            # 流程：
            # 1. 采样 z ~ N(0, I)（或从 code hidden 提取）
            # 2. z → prefix embeddings
            # 3. [prefix ⊕ code] → LLM → 学习 p(code | z)
            #
            # 训练目标：让 LLM 学习根据 latent z 生成代码
            # ================================================================
            code_labels_tensor = code_labels
            code_input_ids_for_kl = code_input_ids  # Save for KL loss computation
            batch_size = code_input_ids.size(0)

            # Option A: Sample z from prior (generation-like)
            # z_sampled = torch.randn(batch_size, self.latent_dim, device=code_input_ids.device)

            # Option B: Extract z from code first (reconstruction-like, better for training)
            # We do a quick forward pass to get hidden states, then extract z
            with torch.no_grad():
                temp_outputs = model(
                    input_ids=code_input_ids,
                    attention_mask=code_attention_mask,
                    output_hidden_states=True
                )
                temp_hidden = temp_outputs.hidden_states[-1]  # (batch, code_len, hidden_dim)

            # Extract z from code hidden states (for encoder training)
            z_code_sampled, mu_code_temp, logvar_code_temp = self.latent_encoder_code(
                temp_hidden,
                code_attention_mask
            )

            # Generate prefix embeddings from z
            prefix_embeds = self.prefix_decoder(z_code_sampled)  # (batch, num_prefix_tokens, hidden_dim)
            num_prefix_tokens = prefix_embeds.size(1)

            # Get code token embeddings
            # Try multiple possible locations for embedding layer
            embed_layer = None

            if hasattr(model, 'transformer') and hasattr(model.transformer, 'wte'):
                embed_layer = model.transformer.wte  # GPT-2 style
            elif hasattr(model, 'model') and hasattr(model.model, 'embed_tokens'):
                embed_layer = model.model.embed_tokens  # LLaMA style
            elif hasattr(model, 'get_input_embeddings'):
                embed_layer = model.get_input_embeddings()  # Generic method
            elif hasattr(model, 'base_model') and hasattr(model.base_model, 'get_input_embeddings'):
                embed_layer = model.base_model.get_input_embeddings()  # LoRA/PEFT wrapped model
            else:
                # Last resort: search for embedding layer
                for name, module in model.named_modules():
                    if isinstance(module, torch.nn.Embedding) and 'embed' in name.lower():
                        embed_layer = module
                        print(f"Found embedding layer: {name}")
                        break

            if embed_layer is None:
                raise AttributeError(
                    f"Cannot find embedding layer in model. "
                    f"Model type: {type(model)}, "
                    f"Available attributes: {dir(model)[:10]}..."
                )

            code_embeds = embed_layer(code_input_ids)  # (batch, code_len, hidden_dim)

            # Ensure prefix_embeds has the same dtype as code_embeds
            # This is important because model might use bfloat16/float16
            prefix_embeds = prefix_embeds.to(dtype=code_embeds.dtype, device=code_embeds.device)

            # Concatenate prefix embeddings with code embeddings
            combined_embeds = torch.cat([prefix_embeds, code_embeds], dim=1)  # (batch, num_prefix + code_len, hidden_dim)

            # Adjust attention mask
            prefix_attention_mask = torch.ones(batch_size, num_prefix_tokens, device=code_attention_mask.device)
            combined_attention_mask = torch.cat([prefix_attention_mask, code_attention_mask], dim=1)

            # Adjust labels (prefix tokens should be ignored in CE loss)
            prefix_labels = torch.full((batch_size, num_prefix_tokens), -100, device=code_labels.device)
            combined_labels = torch.cat([prefix_labels, code_labels], dim=1)
            code_labels_tensor = combined_labels

            # Forward pass with prefix + code embeddings
            # LLM learns p(code | prefix(z))
            outputs = model(
                inputs_embeds=combined_embeds,
                attention_mask=combined_attention_mask,
                output_hidden_states=True
            )

            # Store mu_code and logvar_code for VAE loss later
            stored_mu_code = mu_code_temp
            stored_logvar_code = logvar_code_temp

            # Store num_prefix_tokens for KL loss alignment
            stored_num_prefix_tokens = num_prefix_tokens

            # Forward pass for teacher model (code only, no prefix)
            with torch.no_grad():
                outputs_gt = model_pretrain(
                    input_ids=code_input_ids,
                    attention_mask=code_attention_mask,
                    output_hidden_states=True
                )

        else:
            # ================================================================
            # NON-LATENT MODE: Full sequence (prompt + code)
            # ================================================================
            labels = inputs.pop('labels', None)  # Remove 'labels' if exists
            code_input_ids_for_kl = inputs.get('input_ids')  # Save for KL loss

            # Forward pass for dp model
            outputs = model(**inputs, output_hidden_states=True)

            # Forward pass for nodp model (teacher model)
            with torch.no_grad():
                outputs_gt = model_pretrain(**inputs, output_hidden_states=True)

            code_labels_tensor = labels

        # Save past state if it exists
        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        # dp model logits and labels, compute cross-entropy loss
        logits = outputs.logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = code_labels_tensor[..., 1:].contiguous()  # Align logits and labels by one position

        # Compute sequence lengths
        seq_lens = (shift_labels != -100).sum(dim=1)

        # Directly compute cross-entropy loss, ignoring -100 values in shift_labels
        loss = F.cross_entropy(shift_logits.permute(0, 2, 1), shift_labels, ignore_index=-100)

        # ====================================================================
        # Lambda KL Scheduling Strategy
        # ====================================================================
        # Options for lambda_kl decay (choose one):

        # OPTION 1: Smooth Exponential Decay (RECOMMENDED - no spikes!)
        def compute_lambda_kl_smooth(step):
            """
            Smooth exponential decay from max_lambda_kl to min_lambda_kl
            Used for structural KL loss (AST tokens) to preserve code structure
            """
            lambda_kl = self.min_lambda_kl + (self.max_lambda_kl - self.min_lambda_kl) * math.exp(-self.alpha * step)
            return lambda_kl

        # OPTION 2: Cosine Annealing (smooth and well-studied)
        def compute_lambda_kl_cosine(step, total_steps=320):
            """Cosine annealing schedule"""
            progress = min(step / total_steps, 1.0)
            lambda_kl = self.min_lambda_kl + 0.5 * (self.max_lambda_kl - self.min_lambda_kl) * \
                        (1 + math.cos(math.pi * progress))
            return lambda_kl

        # OPTION 3: Original Step-wise Decay (has loss spikes - NOT recommended)
        def compute_lambda_kl_stepwise(step, step_interval=20):
            """Original step-wise decay (causes training instability)"""
            effective_step = (step // step_interval) * step_interval
            lambda_kl = self.min_lambda_kl + (self.max_lambda_kl - self.min_lambda_kl) * math.exp(-self.alpha * effective_step)
            return lambda_kl

        # OPTION 4: Warmup + Smooth Decay (best for DP training)
        def compute_lambda_kl_warmup(step, warmup_steps=50):
            """Warmup followed by smooth exponential decay"""
            if step < warmup_steps:
                # Linear warmup from 0 to max_lambda
                lambda_kl = self.max_lambda_kl * (step / warmup_steps)
            else:
                # Smooth exponential decay
                adjusted_step = step - warmup_steps
                lambda_kl = self.min_lambda_kl + (self.max_lambda_kl - self.min_lambda_kl) * \
                            math.exp(-self.alpha * adjusted_step)
            return lambda_kl

        # ====================================================================
        # SELECT SCHEDULE (change this line to switch strategies)
        # ====================================================================
        lambda_kl = compute_lambda_kl_smooth(step)  # RECOMMENDED: Use smooth decay
        # lambda_kl = compute_lambda_kl_cosine(step, total_steps=320)
        # lambda_kl = compute_lambda_kl_warmup(step, warmup_steps=50)
        # lambda_kl = compute_lambda_kl_stepwise(step)  # Original (not recommended)

        # if self.global_step < kl_step:
        # Compute KL divergence loss
        logits_gt = outputs_gt.logits[..., :-1, :].contiguous()

        # ====================================================================
        # IMPORTANT FIX: Align dp_probs with teacher logits for KL loss
        # ====================================================================
        # In latent mode:
        #   - shift_logits has shape (batch, prefix_len + code_len - 1, vocab)
        #   - logits_gt has shape (batch, code_len - 1, vocab)
        # We need to skip the prefix part of shift_logits to align with logits_gt
        # ====================================================================
        if is_latent_mode and 'stored_num_prefix_tokens' in locals():
            # Skip prefix tokens in dp model logits to align with teacher
            dp_logits_for_kl = shift_logits[:, stored_num_prefix_tokens:, :]
        else:
            dp_logits_for_kl = shift_logits

        dp_probs = F.log_softmax(dp_logits_for_kl, dim=-1)
        non_dp_probs = F.softmax(logits_gt, dim=-1)

        # Get input_ids for KL loss computation
        # Use code_input_ids_for_kl (actual token IDs, not labels with -100)
        batch_input_ids = code_input_ids_for_kl

        batch_structural_tokens = [
            self.extract_tokens_and_ast_structure(self.tokenizer.decode(ids, skip_special_tokens=True))
            for ids in batch_input_ids
        ]

        kl_loss = self.compute_kl_loss(dp_probs, non_dp_probs, batch_input_ids, batch_structural_tokens, step)

        # Compute latent variable loss if enabled
        latent_loss = 0.0
        alignment_loss = 0.0

        if self.use_latent and self.latent_encoder_code is not None:
            # ===================================================================
            # STAGE 3: Train Encoders (VAE + Alignment Loss)
            # ===================================================================
            # Use stored mu_code and logvar_code from STAGE 2
            # Compute alignment loss with z_prompt from STAGE 1
            # ===================================================================

            # Use the mu and logvar computed in STAGE 2
            if is_latent_mode and 'stored_mu_code' in locals():
                mu_code = stored_mu_code
                logvar_code = stored_logvar_code

                # Reparameterization trick to get z_code
                std = torch.exp(0.5 * logvar_code)
                eps = torch.randn_like(std)
                z_code = mu_code + eps * std
            else:
                # Fallback: Extract from current hidden states (non-latent mode)
                if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                    code_hidden_states_raw = outputs.hidden_states[-1]  # (batch_size, seq_len, hidden_dim)
                else:
                    code_hidden_states_raw = None
                    logger.warning("Hidden states not available. Latent encoder cannot be trained properly.")

                if code_hidden_states_raw is not None:
                    # Create mask: exclude -100 tokens (padding)
                    code_mask = (shift_labels != -100)  # (batch, seq_len-1)
                    code_hidden_states_aligned = code_hidden_states_raw[:, :-1, :]  # Align with labels

                    # Code encoder: E_θ(code) → z_code (VAE)
                    z_code, mu_code, logvar_code = self.latent_encoder_code(
                        code_hidden_states_aligned,
                        code_mask.float()
                    )
                else:
                    z_code = mu_code = logvar_code = None

            if mu_code is not None and logvar_code is not None:

                # ===================================================================
                # Extract Prompt Hidden States (from Stage 1)
                # ===================================================================
                if prompt_hidden_states_batch is not None:
                    # Process each sample's prompt hidden states
                    # Get batch_size from mu_code (works for both latent and non-latent modes)
                    batch_size = mu_code.shape[0]
                    z_prompt_list = []

                    for i in range(batch_size):
                        if prompt_hidden_states_batch[i] is not None:
                            # prompt_hidden_states_batch[i]: (prompt_len, hidden_dim)
                            prompt_hidden = prompt_hidden_states_batch[i].unsqueeze(0)  # (1, prompt_len, hidden_dim)
                            prompt_len = prompt_hidden.shape[1]
                            prompt_mask = torch.ones(1, prompt_len, device=prompt_hidden.device)

                            # Prompt encoder: E_φ(prompt) → z_prompt (Deterministic)
                            z_prompt_i, _, _ = self.latent_encoder_prompt(
                                prompt_hidden,
                                prompt_mask
                            )
                            z_prompt_list.append(z_prompt_i.squeeze(0))  # (latent_dim,)
                        else:
                            # No prompt for this sample, use zero vector
                            latent_dim = self.latent_encoder_prompt.latent_dim
                            z_prompt_list.append(torch.zeros(latent_dim, device=mu_code.device))

                    z_prompt = torch.stack(z_prompt_list)  # (batch_size, latent_dim)

                    # ===================================================================
                    # Compute losses
                    # ===================================================================

                    # 1. VAE loss for code encoder (only z_code, not z_prompt)
                    vae_loss = compute_vae_loss(mu_code, logvar_code, beta=0.1)

                    # 2. Contrastive alignment loss
                    # This encourages z_code and z_prompt to align for matching pairs
                    # Uses InfoNCE loss (similar to CLIP)
                    contrastive_loss = compute_contrastive_alignment_loss(
                        z_code, z_prompt, temperature=0.07
                    )

                    # Total latent loss
                    latent_loss = vae_loss
                    alignment_loss = contrastive_loss

                    # Note: During generation, we only use z_code path
                    # z_prompt is only used during training for contrastive learning
                else:
                    # Fallback: no prompt hidden states (shouldn't happen in latent mode)
                    logger.warning("Prompt hidden states not available for alignment loss.")
                    latent_loss = 0.0
                    alignment_loss = 0.0

        if math.isnan(loss) or math.isnan(kl_loss):
            pdb.set_trace()

        if self.use_latent:
            print(f'In this batch:')
            print(f'  CE loss: {loss:.4f}')
            print(f'  KL loss: {kl_loss:.4f} (λ={lambda_kl:.4f})')
            print(f'  VAE loss: {latent_loss:.4f}')
            print(f'  Alignment loss: {alignment_loss:.4f}')

            # Combine all losses
            # Weight for alignment loss (similar to VAE beta)
            alpha_align = 0.5  # You can tune this
            total_loss = loss + lambda_kl * kl_loss + latent_loss + alpha_align * alignment_loss
            print(f'  Total loss: {total_loss:.4f}')
        else:
            print(f'In this batch, cross-entropy loss is {loss}, kl-loss is {kl_loss}, lambda_kl is {lambda_kl}')
            # Add kl loss to cross-entropy loss
            total_loss = loss + lambda_kl * kl_loss

        return total_loss
        # else:
        #     return loss


    def is_local_master(self) -> bool:
        """
        Whether or not this process is the local (e.g., on one machine if training in a distributed fashion on
        several machines) main process.

        .. warning::

            This method is deprecated, use :meth:`~transformers.Trainer.is_local_process_zero` instead.
        """
        warnings.warn("This method is deprecated, use `Trainer.is_local_process_zero()` instead.", FutureWarning)
        return self.is_local_process_zero()

    def is_local_process_zero(self) -> bool:
        """
        Whether or not this process is the local (e.g., on one machine if training in a distributed fashion on
        several machines) main process.
        """
        return self.args.local_rank in [-1, 0]

    def is_world_master(self) -> bool:
        """
        Whether or not this process is the global main process (when training in a distributed fashion on
        several machines, this is only going to be :obj:`True` for one process).

        .. warning::

            This method is deprecated, use :meth:`~transformers.Trainer.is_world_process_zero` instead.
        """
        warnings.warn("This method is deprecated, use `Trainer.is_world_process_zero()` instead.", FutureWarning)
        return self.is_world_process_zero()

    def is_world_process_zero(self) -> bool:
        """
        Whether or not this process is the global main process (when training in a distributed fashion on
        several machines, this is only going to be :obj:`True` for one process).
        """
        return self.args.local_rank == -1 or torch.distributed.get_rank() == 0

    def save_model(self, output_dir: Optional[str] = None):
        """
        Will save the model, so you can reload it using :obj:`from_pretrained()`.

        Will only save from the world_master process (unless in TPUs).
        """

        # if is_torch_tpu_available():
        #     self._save_tpu(output_dir)
        # elif self.is_world_process_zero():
        self._save(output_dir)

    def _save(self, output_dir: Optional[str] = None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info("Saving model checkpoint to %s", output_dir)
        # Save a trained model and configuration using `save_pretrained()`.
        # They can then be reloaded using `from_pretrained()`
        # if not isinstance(self.model, PreTrainedModel):
            # raise ValueError("Trainer.model appears to not be a PreTrainedModel")

        # model = self.model.module if hasattr(self.model, 'module') else self.model
        # if isinstance(model, PeftModel):
        #     model = model.merge_and_unload()
        
        # pdb.set_trace()

        # ====================================================================
        # Checkpoint Saving Strategy
        # ====================================================================
        # IMPORTANT: self.model is PeftModel, which ONLY saves LoRA adapters!
        #
        # PeftModel.save_pretrained() saves:
        #   - adapter_model.safetensors (LoRA weights only, ~70MB)
        #   - adapter_config.json
        #
        # It does NOT save:
        #   - Base model weights (shared, not duplicated)
        #   - Latent encoders (even though registered as submodules)
        #   - Prefix decoder (even though registered as submodule)
        #
        # Why encoders not saved despite being submodules?
        #   → PeftModel only extracts parameters with 'lora_' in their names
        #   → Our encoders don't have 'lora_' prefix, so they're skipped
        #
        # Therefore, we MUST save encoders separately below (NOT duplication!)
        # ====================================================================

        self.model.save_pretrained(output_dir)  # Saves LoRA adapters only

        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)

        # Good practice: save your training arguments together with the trained model
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))
        torch.save(self.privacy_args, os.path.join(output_dir, "privacy_args.bin"))

        # Save latent encoders and prefix decoder as separate files
        # This is the ONLY place they are saved (not a duplication)
        if self.use_latent:
            # Get the unwrapped model (in case of DeepSpeed wrapping)
            unwrapped_model = self.model.module if hasattr(self.model, 'module') else self.model

            if hasattr(unwrapped_model, 'latent_encoder_code') and unwrapped_model.latent_encoder_code is not None:
                latent_encoder_code_path = os.path.join(output_dir, "latent_encoder_code.bin")
                torch.save(unwrapped_model.latent_encoder_code.state_dict(), latent_encoder_code_path)
                logger.info(f"Saved code latent encoder to {latent_encoder_code_path}")

            if hasattr(unwrapped_model, 'latent_encoder_prompt') and unwrapped_model.latent_encoder_prompt is not None:
                latent_encoder_prompt_path = os.path.join(output_dir, "latent_encoder_prompt.bin")
                torch.save(unwrapped_model.latent_encoder_prompt.state_dict(), latent_encoder_prompt_path)
                logger.info(f"Saved prompt latent encoder to {latent_encoder_prompt_path}")

            if hasattr(unwrapped_model, 'prefix_decoder') and unwrapped_model.prefix_decoder is not None:
                prefix_decoder_path = os.path.join(output_dir, "prefix_decoder.bin")
                torch.save(unwrapped_model.prefix_decoder.state_dict(), prefix_decoder_path)
                logger.info(f"Saved prefix decoder to {prefix_decoder_path}")

        json.dump(
            self.log_history, open(os.path.join(output_dir, "log_history.json"), "w"), indent=4, ensure_ascii=False
        )

    def store_flos(self):
        # Storing the number of floating-point operations that went into the model
        if self.total_flos is not None:
            if self.args.local_rank != -1:
                total_flos = distributed_broadcast_scalars([self.total_flos]).sum().item()
            else:
                total_flos = self.total_flos
            if total_flos > 0:
                self.model.config.total_flos = total_flos

    def _sorted_checkpoints(self, checkpoint_prefix=PREFIX_CHECKPOINT_DIR, use_mtime=False) -> List[str]:
        output_dir_name = os.path.basename(self.args.output_dir)
        checkpoint_prefix = f"{output_dir_name}-{PREFIX_CHECKPOINT_DIR}"

        ordering_and_checkpoint_path = []

        glob_checkpoints = [str(x) for x in Path(self.args.output_dir).glob(f"{checkpoint_prefix}-*")]

        for path in glob_checkpoints:
            if use_mtime:
                ordering_and_checkpoint_path.append((os.path.getmtime(path), path))
            else:
                regex_match = re.match(f".*{checkpoint_prefix}-([0-9]+)", path)
                if regex_match and regex_match.groups():
                    ordering_and_checkpoint_path.append((int(regex_match.groups()[0]), path))

        checkpoints_sorted = sorted(ordering_and_checkpoint_path)
        checkpoints_sorted = [checkpoint[1] for checkpoint in checkpoints_sorted]
        return checkpoints_sorted

    def _rotate_checkpoints(self, use_mtime=False) -> None:
        if self.args.save_total_limit is None or self.args.save_total_limit <= 0:
            return

        # Check if we should delete older checkpoint(s)
        checkpoints_sorted = self._sorted_checkpoints(use_mtime=use_mtime)
        if len(checkpoints_sorted) <= self.args.save_total_limit:
            return

        number_of_checkpoints_to_delete = max(0, len(checkpoints_sorted) - self.args.save_total_limit)
        checkpoints_to_be_deleted = checkpoints_sorted[:number_of_checkpoints_to_delete]
        for checkpoint in checkpoints_to_be_deleted:
            logger.info("Deleting older checkpoint [{}] due to args.save_total_limit".format(checkpoint))
            shutil.rmtree(checkpoint)

    def evaluate(self, log_results=True, epoch=None) -> Dict[str, float]:
        """
        Run evaluation and returns metrics.

        The calling script will be responsible for providing a method to compute metrics, as they are
        task-dependent (pass it to the init :obj:`compute_metrics` argument).

        You can also subclass and override this method to inject custom behavior.

        Args:
            log_results:
                Store the results in `self.log_history` and print to stdout.

        Returns:
            A dictionary containing the evaluation loss and the potential metrics computed from the predictions.
        """

        eval_dataloader = self.get_eval_dataloader(self.eval_dataset)
        eval_output = self.prediction_loop(eval_dataloader, description="Evaluate eval split")

        # val_dataloader = self.get_eval_dataloader(self.val_dataset)
        # val_output = self.prediction_loop(val_dataloader, description="Evaluate val split")

        train_sampler = self._get_train_sampler(shuffle=False)  # Don't shuffle during evaluation!
        train_dataloader = self.get_train_dataloader(train_sampler=train_sampler)
        train_output = self.prediction_loop(train_dataloader, description="Evaluate train split")

        metrics = {
            "train": train_output.metrics,
            "eval": eval_output.metrics,
            # "val": val_output.metrics,
            "epoch": epoch,
            "lr": [pg["lr"] for pg in self.optimizer.param_groups],
        }

        if hasattr(self.optimizer, 'privacy_engine'):
            pe = self.optimizer.privacy_engine
            privacy_metrics = pe.get_privacy_spent(accounting_mode="all", lenient=True)
            privacy_stats = pe.get_training_stats()
            metrics = {**metrics, **privacy_metrics, **privacy_stats}

        # # Generate with beam search.
        # if not self.args.skip_generation:
        #     self.generate_and_write_to_file()

        if log_results:
            self.log(metrics)

            # Save log history always! This must appear after the `log_history` is updated.
            json.dump(
                self.log_history,
                open(os.path.join(self.args.output_dir, "log_history.json"), "w"),
                indent=2,
                ensure_ascii=False
            )

        return metrics

    def _get_loader_by_split(self, split):
        if split == "train":
            loader = self.get_train_dataloader()
        else:
            if split == "val":
                loader = self.get_eval_dataloader(self.val_dataset)
            elif split == "eval":
                loader = self.get_eval_dataloader(self.eval_dataset)
            else:
                raise ValueError(f"Unknown split: {split}")
        return loader

    def _get_prompt_dataset_by_split(self, split):
        return {
            "train": self.generation_stuff["train_prompts"],
            # "val": self.generation_stuff["val_prompts"],
            "eval": self.generation_stuff["eval_prompts"],
        }[split]

    def generate_and_write_to_file(self, num_generations_to_print=6, **decoding_kwargs):
        # Pass in the additional decoding stuff from `decoding_kwargs`.

        models = (self.model,)
        model_tags = ("model",)
        all_generations = {model_tag: {} for model_tag in model_tags}

        for this_model, this_model_tag in utils.zip_(models, model_tags):
            kwargs = dict(model=this_model, tokenizer=self.tokenizer, device=self.args.device)
            this_generations = all_generations[this_model_tag]

            for split in ("train", "eval"):
                # Don't use the loader to avoid duplicated prompts!
                prompt_dataset = self._get_prompt_dataset_by_split(split)
                if split == "train":  # Don't waste compute on sanity checks.
                    max_generations = self.args.max_generations_train
                elif split in ('val', 'valid'):  # Use val and valid interchangeably.
                    max_generations = self.args.max_generations_valid
                else:
                    max_generations = self.args.max_generations

                full_generations, unstripped_generations, generations, references = decoding_utils.generate(
                    prompt_dataset=prompt_dataset, max_generations=max_generations,
                    **kwargs, **decoding_kwargs
                )
                this_generations[split] = dict(
                    full_generations=full_generations,
                    unstripped_generations=unstripped_generations,
                    generations=generations,
                    references=references,
                )

                def pretty_format(lines):
                    """A useful helper to make printted generationed look nice."""
                    return '\n'.join([repr(line) for line in lines[:num_generations_to_print]])

                # Various visuals.
                print(f" --- split {split} --- ")
                print(f" *** full generations *** ")
                print(pretty_format(full_generations))
                print(f" *** unstripped generations *** ")
                print(pretty_format(unstripped_generations))
                print(f" *** generations *** ")
                print(pretty_format(generations))
                print(f" *** references *** ")
                print(pretty_format(references))
                print(f" *** num generations: {len(generations)}, num references: {len(references)} *** ")

                # Store generations for BLEU.
                counter = self.global_step if self.global_step is not None else -1
                generations_path = os.path.join(
                    self.args.output_dir,
                    f'generations_{this_model_tag}', f'{split}', f'global_step_{counter:08d}.txt'
                )
                os.makedirs(os.path.dirname(generations_path), exist_ok=True)
                with open(generations_path, 'w') as f:
                    f.writelines([line + '\n' for line in generations])
                logger.warning(f"Wrote generations to {generations_path}")

    def prediction_loop(
        self, dataloader: DataLoader, description: str, prediction_loss_only: Optional[bool] = None
    ) -> PredictionOutput:

        prediction_loss_only = (
            prediction_loss_only if prediction_loss_only is not None else self.args.prediction_loss_only
        )

        assert not getattr(
            self.model.config, "output_attentions", False
        ), "The prediction loop does not work with `output_attentions=True`."
        assert not getattr(
            self.model.config, "output_hidden_states", False
        ), "The prediction loop does not work with `output_hidden_states=True`."

        batch_size = dataloader.batch_size
        logger.info("***** Running %s *****", description)
        logger.info("  Num examples = %d", self.num_examples(dataloader))
        logger.info("  Batch size = %d", batch_size)

        self.model.eval()
        models = (self.model,)
        model_tags = ("model",)

        def create_record():
            return dict(
                eval_losses=[], entropy_losses=[], tok_logprobs=[], lin_logprobs=[],
            )

        records = {model_tag: create_record() for model_tag in model_tags}
        preds = label_ids = None

        if self.args.past_index >= 0:
            self._past = None

        def eval_stats(inputs, loss, logits, labels):
            if loss is not None:
                batch_size = inputs['input_ids'].size(0)
                eval_loss = [loss] * batch_size
            else:
                eval_loss = [-1]

            if logits is not None:
                logits = logits[..., :-1, :]
                labels = labels[..., 1:]

                valid_locations = (labels != -100)
                all_log_probs = logits.log_softmax(dim=-1)  # (B, L, V).
                entropy = -(all_log_probs.exp() * all_log_probs).sum(dim=-1)  # (B, L).
                entropy = entropy[valid_locations]

                logprob = F.cross_entropy(logits.permute(0, 2, 1), labels, reduction="none")  # (B, L).
            else:
                entropy, logprob = [-1], [-1]

            return eval_loss, entropy, logprob

        disable_tqdm = not self.is_local_process_zero() or self.args.disable_tqdm
        for batch_idx, inputs in tqdm(enumerate(dataloader), desc=description, disable=disable_tqdm):
            for this_model, this_model_tag in utils.zip_(models, model_tags):
                this_record = records[this_model_tag]
                loss, logits, labels = self.prediction_step(this_model, inputs, prediction_loss_only)
                eval_loss, entropy, logprob = eval_stats(inputs, loss, logits, labels)
                this_record["eval_losses"].extend(eval_loss)
                this_record["entropy_losses"].extend(entropy.tolist())
                this_record["tok_logprobs"].extend(logprob.view(-1).tolist())
                this_record["lin_logprobs"].extend(logprob.sum(dim=-1).view(-1).tolist())

            if 0 < self.args.max_eval_batches <= batch_idx + 1:
                break

        if self.args.past_index and hasattr(self, "_past"):
            # Clean the state at the end of the evaluation loop
            delattr(self, "_past")

        for record_key, record_value in records.items():
            this_record = records[record_key]
            for key, value in this_record.items():
                if isinstance(value, (list, tuple)):
                    this_record[key] = np.mean(value)

        metrics = records

        return PredictionOutput(predictions=preds, label_ids=label_ids, metrics=metrics)

    def prediction_step(
        self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]], prediction_loss_only: bool
    ) -> Tuple[Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]]:

        has_labels = all(inputs.get(k) is not None for k in self.args.label_names)
        inputs = self._prepare_inputs(inputs)

        with torch.no_grad():
            outputs = model(**inputs)
            loss = outputs.loss
            if has_labels:  # The .mean() is to reduce in case of distributed training
                loss = loss.mean().item()
            logits = outputs.logits

            if self.args.past_index >= 0:
                self._past = outputs[self.args.past_index if has_labels else self.args.past_index - 1]

        if prediction_loss_only:
            return loss, None, None

        if has_labels:
            labels = tuple(inputs.get(name).detach() for name in self.args.label_names)
            if len(labels) == 1:
                labels = labels[0]
        else:
            labels = None

        return loss, logits, labels

    def floating_point_ops(self, inputs: Dict[str, Union[torch.Tensor, Any]]):
        """
        For models that inherit from :class:`~transformers.PretrainedModel`, uses
        that method to compute the number of floating point operations for every backward + forward pass. If using
        another model, either implement such a method in the model or subclass and override this method.

        Args:
            model (:obj:`nn.Module`):
                The model to evaluate.
            inputs (:obj:`Dict[str, Union[torch.Tensor, Any]]`):
                The inputs and targets of the model.

        Returns:
            :obj:`int`: The number of floating-point operations.
        """

        if isinstance(self.model, torch.nn.DataParallel) or isinstance(
            self.model, torch.nn.parallel.DistributedDataParallel
        ):
            model = self.model.module
        else:
            model = self.model

        if hasattr(model, "floating_point_ops"):
            return model.floating_point_ops(inputs)

        else:
            return 0
