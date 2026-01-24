"""
Latent Variable Encoder for Privacy-Preserving Code Synthesis

This module implements a latent variable encoder that learns to encode
prompt-code pairs into a latent representation z. During generation,
this latent variable can be sampled to generate diverse code snippets
without directly using the prompts.

Architecture:
    - Input: Concatenated prompt and code embeddings from the LLM
    - Encoder: Multi-layer Transformer or MLP
    - Output: Latent variable z ~ N(μ(c), σ²(c))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentEncoder(nn.Module):
    """
    Encodes code snippets into a latent variable z.

    The encoder learns to capture the semantic information from the code,
    which can later be used to generate new code snippets conditionally.

    Args:
        input_dim: Dimension of input hidden states from LLM
        latent_dim: Dimension of latent variable z
        num_layers: Number of transformer/MLP layers
        use_vae: Whether to use VAE (True) or deterministic encoding (False)
    """

    def __init__(self, input_dim=1536, latent_dim=768, num_layers=2, use_vae=True):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.use_vae = use_vae

        # Multi-layer encoder
        layers = []
        current_dim = input_dim
        hidden_dims = [input_dim // (2 ** i) for i in range(num_layers)]

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            current_dim = hidden_dim

        self.encoder = nn.Sequential(*layers)

        # Output layers for mean and log variance (for VAE)
        self.fc_mu = nn.Linear(current_dim, latent_dim)
        if use_vae:
            self.fc_logvar = nn.Linear(current_dim, latent_dim)

    def forward(self, hidden_states, attention_mask=None):
        """
        Encode hidden states into latent variable z.

        Args:
            hidden_states: (batch_size, seq_len, hidden_dim) from LLM
            attention_mask: (batch_size, seq_len) attention mask

        Returns:
            z: (batch_size, latent_dim) latent variable
            mu: (batch_size, latent_dim) mean
            logvar: (batch_size, latent_dim) log variance (if VAE)
        """
        # Pooling: average over non-masked tokens
        if attention_mask is not None:
            # Use hidden_states.dtype to match the model's dtype (bfloat16 or float32)
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).to(hidden_states.dtype)
            sum_hidden = torch.sum(hidden_states * mask_expanded, 1)
            sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
            pooled = sum_hidden / sum_mask
        else:
            pooled = hidden_states.mean(dim=1)

        # Encode
        encoded = self.encoder(pooled)

        # Compute mu and logvar
        mu = self.fc_mu(encoded)

        if self.use_vae:
            logvar = self.fc_logvar(encoded)
            # Reparameterization trick
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
            return z, mu, logvar
        else:
            return mu, mu, None

    def sample_prior(self, batch_size, device, dtype=None):
        """
        Sample from the prior distribution N(0, I).

        Args:
            batch_size: Number of samples to generate
            device: Device to create tensors on
            dtype: Data type for the sampled tensor (default: infer from fc_mu weights)

        Returns:
            z: (batch_size, latent_dim) sampled latent variables
        """
        if dtype is None:
            # Infer dtype from model parameters
            dtype = self.fc_mu.weight.dtype
        return torch.randn(batch_size, self.latent_dim, device=device, dtype=dtype)


class LatentConditionedDecoder(nn.Module):
    """
    Projects latent variable z into the LLM's input space for conditional generation.

    This module transforms the latent variable into a sequence of tokens/embeddings
    that can be prepended to the LLM input to condition code generation.

    Args:
        latent_dim: Dimension of latent variable z
        hidden_dim: Dimension of LLM hidden states
        num_prompt_tokens: Number of virtual prompt tokens to generate
    """

    def __init__(self, latent_dim=768, hidden_dim=1536, num_prompt_tokens=8):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_prompt_tokens = num_prompt_tokens

        # Project latent to prompt embeddings
        self.latent_to_prompt = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim * num_prompt_tokens),
            nn.Tanh()
        )

    def forward(self, z):
        """
        Transform latent variable into prompt embeddings.

        Args:
            z: (batch_size, latent_dim) latent variable

        Returns:
            prompt_embeds: (batch_size, num_prompt_tokens, hidden_dim)
        """
        batch_size = z.size(0)
        prompt_flat = self.latent_to_prompt(z)  # (batch_size, hidden_dim * num_prompt_tokens)
        prompt_embeds = prompt_flat.view(batch_size, self.num_prompt_tokens, self.hidden_dim)
        return prompt_embeds


def compute_vae_loss(mu, logvar, beta=1.0):
    """
    Compute KL divergence loss for VAE.

    KL(q(z|x) || p(z)) where p(z) = N(0, I)

    Args:
        mu: (batch_size, latent_dim) mean of q(z|x)
        logvar: (batch_size, latent_dim) log variance of q(z|x)
        beta: Weight for KL loss (beta-VAE)

    Returns:
        kl_loss: Scalar KL divergence loss
    """
    # KL divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    kl_loss = beta * kl_div.mean()
    return kl_loss


def compute_contrastive_alignment_loss(z_code, z_prompt, temperature=0.07):
    """
    Compute contrastive alignment loss between code and prompt embeddings.

    This encourages the latent representations of matching (prompt, code) pairs
    to be close, while pushing apart mismatched pairs.

    Args:
        z_code: (batch_size, latent_dim) latent representations of code
        z_prompt: (batch_size, latent_dim) latent representations of prompts
        temperature: Temperature parameter for softmax (default: 0.07)

    Returns:
        alignment_loss: Scalar contrastive alignment loss

    Loss formulation:
        For each sample i:
        L_i = -log( exp(sim(z_code_i, z_prompt_i) / τ) /
                    Σ_j exp(sim(z_code_i, z_prompt_j) / τ) )

        This is the InfoNCE loss used in contrastive learning (e.g., SimCLR, CLIP)
    """
    batch_size = z_code.size(0)

    # Normalize embeddings to unit sphere for cosine similarity
    z_code_norm = F.normalize(z_code, p=2, dim=1)  # (batch_size, latent_dim)
    z_prompt_norm = F.normalize(z_prompt, p=2, dim=1)  # (batch_size, latent_dim)

    # Compute similarity matrix: (batch_size, batch_size)
    # similarity[i, j] = cosine_sim(z_code_i, z_prompt_j)
    similarity_matrix = torch.matmul(z_code_norm, z_prompt_norm.t()) / temperature

    # Create labels: positive pairs are on the diagonal
    labels = torch.arange(batch_size, device=z_code.device)

    # Compute cross-entropy loss
    # This is equivalent to InfoNCE loss
    loss_code_to_prompt = F.cross_entropy(similarity_matrix, labels)

    # Symmetric loss: also compute prompt → code direction
    loss_prompt_to_code = F.cross_entropy(similarity_matrix.t(), labels)

    # Average both directions
    alignment_loss = (loss_code_to_prompt + loss_prompt_to_code) / 2.0

    return alignment_loss


def compute_pairwise_contrastive_loss(z_code, z_prompt, margin=1.0):
    """
    Alternative contrastive loss using pairwise margin-based formulation.

    L_align = Σ_i [sim(z(p_i, c_i), z(p_i, c_i)) - sim(z(p_i, c_j), z(p_j, c_i))]

    Args:
        z_code: (batch_size, latent_dim) latent representations of code
        z_prompt: (batch_size, latent_dim) latent representations of prompts
        margin: Margin for contrastive loss

    Returns:
        pairwise_loss: Scalar pairwise contrastive loss
    """
    batch_size = z_code.size(0)

    # Normalize embeddings
    z_code_norm = F.normalize(z_code, p=2, dim=1)
    z_prompt_norm = F.normalize(z_prompt, p=2, dim=1)

    # Compute similarity matrix
    similarity_matrix = torch.matmul(z_code_norm, z_prompt_norm.t())  # (batch, batch)

    # Positive similarities (diagonal)
    pos_sim = torch.diagonal(similarity_matrix)  # (batch,)

    # Negative similarities (off-diagonal)
    # For each sample i, compute average similarity to all other prompts
    mask = torch.eye(batch_size, device=z_code.device).bool()
    neg_sim = similarity_matrix.masked_fill(mask, 0).sum(dim=1) / (batch_size - 1)

    # Contrastive loss: maximize positive similarity, minimize negative similarity
    # Loss = max(0, margin - (pos_sim - neg_sim))
    loss = F.relu(margin - (pos_sim - neg_sim)).mean()

    return loss
