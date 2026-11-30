import torch
from torch import nn


def _xavier(layer):
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)


class MicrostateContext(nn.Module):
    """Encode state identity, transitions, segment position and window statistics."""

    def __init__(self):
        super().__init__()
        self.state = nn.Embedding(4, 16)
        self.transition = nn.Embedding(17, 16)
        self.phi = nn.Sequential(nn.Linear(45, 64), nn.GELU(), nn.LayerNorm(64), nn.Linear(64, 32))
        nn.init.normal_(self.state.weight, std=0.02)
        nn.init.normal_(self.transition.weight, std=0.02)
        _xavier(self.phi[0])
        _xavier(self.phi[-1])

    def forward(self, states):
        _, time = states.shape
        position = torch.arange(time, device=states.device).expand_as(states)
        switch = torch.zeros_like(states, dtype=torch.bool)
        switch[:, 1:] = states[:, 1:] != states[:, :-1]
        start = torch.where(switch, position, 0).cummax(dim=1).values
        end_mask = torch.zeros_like(switch)
        end_mask[:, :-1] = switch[:, 1:]
        end = torch.where(end_mask, position, time - 1).flip([1]).cummin(dim=1).values.flip([1])
        length = end - start + 1
        elapsed = position - start + 1

        left = torch.where(switch, position, -2 * time).cummax(dim=1).values
        right = torch.where(switch, position, 2 * time).flip([1]).cummin(dim=1).values.flip([1])
        distance = torch.minimum(position - left, right - position)
        proximity = torch.exp(-distance / 3) * switch.any(dim=1, keepdim=True)
        local = torch.stack((elapsed / time, elapsed / length, switch, proximity), dim=-1)

        transition = torch.full_like(states, 16)
        transition[:, 1:] = torch.where(switch[:, 1:], 4 * states[:, :-1] + states[:, 1:], 16)
        membership = states.unsqueeze(-1) == torch.arange(4, device=states.device)
        counts = membership.sum(dim=1)
        starts = position == start
        segments = (membership & starts.unsqueeze(-1)).sum(dim=1)
        switch_rate = switch.sum(dim=1, keepdim=True) / max(time - 1, 1)
        window = torch.cat((counts / time, counts / segments.clamp_min(1) / time, switch_rate), dim=-1)
        embedding = self.state(states)
        context = torch.cat((embedding, self.transition(transition), local.to(embedding.dtype),
                             window.to(embedding.dtype).unsqueeze(1).expand(-1, time, -1)), dim=-1)
        return self.phi(context)


class InitialFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal_norm = nn.LayerNorm(256)
        self.spatial_norm = nn.LayerNorm(256)
        self.temporal_gate = self._gate()
        self.spatial_gate = self._gate()

    @staticmethod
    def _gate():
        gate = nn.Sequential(nn.Linear(1024, 128), nn.GELU(), nn.Linear(128, 8))
        _xavier(gate[0])
        nn.init.normal_(gate[2].weight, std=0.02)
        nn.init.zeros_(gate[2].bias)
        return gate

    def forward(self, temporal, spatial):
        relation = torch.cat((self.temporal_norm(temporal), self.spatial_norm(spatial),
                              temporal - spatial, temporal * spatial), dim=-1)
        gt = 2 * self.temporal_gate(relation).sigmoid().repeat_interleave(32, dim=-1)
        gs = 2 * self.spatial_gate(relation).sigmoid().repeat_interleave(32, dim=-1)
        return gt * temporal + gs * spatial


class MicrostateGate(nn.Module):
    """One scalar gate per time point for a projected query or key."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(256)
        self.feature = nn.Linear(256, 1)
        self.context = nn.Linear(32, 1)
        self.bias = nn.Parameter(torch.tensor(2.0))
        for layer in (self.feature, self.context):
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)

    def forward(self, feature, context):
        return torch.sigmoid(self.feature(self.norm(feature)) + self.context(context) + self.bias)


class InteractionFeature(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_norm = nn.LayerNorm(256)
        self.ffn = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 256))
        self.output_norm = nn.LayerNorm(256)
        self.dropout = nn.Dropout(0.1)

    def forward(self, query, response):
        hidden = self.attention_norm(query + self.dropout(response))
        return self.output_norm(hidden + self.dropout(self.ffn(hidden)))


class ContextConditionedModulation(nn.Module):
    """The modulation operator Ψ produces the branch update C_b."""

    def __init__(self):
        super().__init__()
        self.feature = nn.Linear(256, 256)
        self.response = nn.Linear(256, 256)
        self.query = nn.Linear(256, 256)
        self.context = nn.Linear(32, 256)
        self.feature_norm = nn.LayerNorm(256)
        self.gate_norm = nn.LayerNorm(256)
        self.output = nn.Linear(256, 256)
        for layer in (self.feature, self.response, self.query, self.context, self.output):
            _xavier(layer)

    def forward(self, response, shared, context):
        feature = self.feature_norm(self.feature(response).relu())
        gate = self.response(response) + self.query(shared) + self.context(context)
        return self.output(feature * self.gate_norm(gate.relu())).relu()


class MGIB(nn.Module):
    """Microstate-Guided Interaction Block (Fig. 2)."""

    def __init__(self):
        super().__init__()
        self.key_gate = MicrostateGate()
        self.query = nn.Linear(256, 256)
        self.key = nn.Linear(256, 256)
        self.value = nn.Linear(256, 256)
        self.projection = nn.Linear(256, 256)
        self.attention_dropout = nn.Dropout(0.1)
        self.interaction_feature = InteractionFeature()
        self.context_modulation = ContextConditionedModulation()

    @staticmethod
    def _heads(x):
        return x.unflatten(-1, (4, 64)).transpose(1, 2)

    def forward(self, shared, branch, context, query_gate):
        q = self._heads(self.query(shared) * query_gate)
        k = self._heads(self.key(branch) * self.key_gate(branch, context))
        v = self._heads(self.value(branch))
        weights = (q @ k.transpose(-1, -2) / 8.0).softmax(dim=-1)
        response = (self.attention_dropout(weights) @ v).transpose(1, 2).flatten(2)
        response = self.projection(response)
        return self.interaction_feature(shared, response), self.context_modulation(response, shared, context)


class AttentionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(256, 4, dropout=0.1, batch_first=True)
        self.refine = InteractionFeature()

    def forward(self, query, source):
        response, _ = self.attention(query, source, source, need_weights=False)
        return self.refine(query, response)


class MGFR(nn.Module):
    """Microstate-Guided Fusion Refiner. Each time point contributes one token."""

    def __init__(self):
        super().__init__()
        self.temporal_projection = nn.Linear(128 * 19, 256)
        self.spatial_projection = nn.Linear(128 * 19, 256)
        self.context = MicrostateContext()
        self.initial_fusion = InitialFusion()
        self.shared_query_gate = MicrostateGate()
        self.temporal_mgib = MGIB()
        self.spatial_mgib = MGIB()
        self.update_dropout = nn.Dropout(0.1)
        self.update_norm = nn.LayerNorm(256)
        self.temporal_cross_attention = AttentionEncoder()
        self.spatial_cross_attention = AttentionEncoder()
        self.final_self_attention = AttentionEncoder()
        self.output_projection = nn.Linear(256, 256 * 19)

    def forward(self, temporal, spatial, states):
        if temporal.shape != spatial.shape or temporal.ndim != 4:
            raise ValueError("Expected two feature maps with shape [B,128,T,19]")
        batch, channels, time, nodes = temporal.shape
        if (channels, nodes) != (128, 19) or states.shape != (batch, time) or time == 0:
            raise ValueError("Features and microstate labels must share batch and time dimensions")
        temporal = self.temporal_projection(temporal.transpose(1, 2).flatten(2))
        spatial = self.spatial_projection(spatial.transpose(1, 2).flatten(2))
        context = self.context(states)
        initial = self.initial_fusion(temporal, spatial)
        gate = self.shared_query_gate(initial, context)
        temporal, update_t = self.temporal_mgib(initial, temporal, context, gate)
        spatial, update_s = self.spatial_mgib(initial, spatial, context, gate)
        updated = self.update_norm(initial + self.update_dropout(update_t + update_s))

        temporal = self.temporal_cross_attention(updated, temporal)
        spatial = self.spatial_cross_attention(updated, spatial)
        merged = temporal + spatial
        final = self.final_self_attention(merged, merged)
        return self.output_projection(final).reshape(batch, time, 256, nodes).transpose(1, 2)
