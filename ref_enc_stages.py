import sys, numpy as np, torch
sys.path.insert(0,'/tmp/cbrepo/src')
from safetensors.torch import load_file
from chatterbox.models.s3gen import S3Gen
from chatterbox.models.s3gen.const import S3GEN_SIL
import torch.nn.functional as F
torch.set_num_threads(1)
D='/tmp/models/nano'; OUT='/tmp/ref/rst'
ck = torch.load(f'{D}/conds.pt', map_location='cpu', weights_only=True)
ref = ck['gen']
toks = np.fromfile('/tmp/ref/t3_speech_tokens.i64', dtype=np.int64)
toks = torch.from_numpy(toks).long().unsqueeze(0)
toks = toks[toks < 6561].unsqueeze(0)
toks = torch.cat([toks, torch.tensor([S3GEN_SIL]*3).long().unsqueeze(0)], dim=1)

s3 = S3Gen(meanflow=True)
s3.load_state_dict(load_file(f'{D}/s3gen_meanflow.safetensors'), strict=True)
s3.eval()
enc = s3.flow.encoder

saved = {}
def save(name, t):
    a = t.detach().float().numpy()
    a.tofile(f'{OUT}_{name}.f32')
    saved[name] = list(a.shape)

with torch.inference_mode():
    token = torch.concat([ref['prompt_token'], toks], dim=1)
    mask = torch.ones(1, token.shape[1], 1)
    tokemb = s3.flow.input_embedding(token.long()) * mask
    save('token_emb', tokemb[0])

    # hook each submodule of the encoder in forward order
    order = []
    def mk(name):
        def hook(m, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            save(name, t)
        return hook
    handles = []
    handles.append(enc.embed.register_forward_hook(mk('00_emb')))
    handles.append(enc.embed.pos_enc.register_forward_hook(mk('00_posraw')))
    handles.append(enc.encoders[0].self_attn.register_forward_hook(mk('02_l0_attn')))
    handles.append(enc.pre_lookahead_layer.register_forward_hook(mk('01_pre')))
    for i, l in enumerate(enc.encoders):
        handles.append(l.register_forward_hook(mk(f'02_l{i}')))
    handles.append(enc.up_layer.register_forward_hook(mk('03_uplayer')))
    handles.append(enc.up_embed.register_forward_hook(mk('05_upemb')))
    for i, l in enumerate(enc.up_encoders):
        handles.append(l.register_forward_hook(mk(f'06_u{i}')))
    handles.append(enc.after_norm.register_forward_hook(mk('07_after')))
    h, masks = enc(tokemb, torch.tensor([token.shape[1]]))
    for hd in handles: hd.remove()
    save('final', h[0])
    # pos_emb as the encoder computes it
    # (captured by the pos_enc hook as 00_posraw)
print('saved', len(saved))
for k,v in saved.items(): print(k, v)
