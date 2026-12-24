import sys, numpy as np, torch
sys.path.insert(0,'/tmp/cbrepo/src')
from safetensors.torch import load_file
from chatterbox.models.s3gen import S3Gen
import torch.nn.functional as F
torch.set_num_threads(1)
D='/tmp/models/nano'; OUT='/tmp/ref/dst'
ck = torch.load(f'{D}/conds.pt', map_location='cpu', weights_only=True)
s3 = S3Gen(meanflow=True); s3.load_state_dict(load_file(f'{D}/s3gen_meanflow.safetensors'), strict=True); s3.eval()
flow = s3.flow; est = flow.decoder.estimator
z = torch.from_numpy(np.fromfile('/tmp/ref/flow_z.f32', dtype=np.float32).reshape(1,80,642))
mu = torch.from_numpy(np.fromfile('/tmp/ref/rust_proj.f32', dtype=np.float32).reshape(642,80).T).unsqueeze(0)
pf = torch.from_numpy(np.fromfile(f'{D}/conds_prompt_feat.f32', dtype=np.float32).reshape(500,80))
conds = torch.zeros(1,642,80); conds[:, :500] = pf; conds = conds.transpose(1,2)
emb = torch.from_numpy(np.fromfile(f'{D}/conds_gen_embedding.f32', dtype=np.float32).reshape(1,192))
emb = F.normalize(emb, dim=1); emb = flow.spk_embed_affine_layer(emb)
mask = torch.ones(1,1,642)
def save(name, t):
    t.detach().float().numpy().tofile(f'{OUT}_{name}.f32')
hs = []
hs.append(est.down_blocks[0][0].register_forward_hook(lambda m,i,o: save('d0', o)))
for i, b in enumerate(est.down_blocks[0][1]):
    hs.append(b.register_forward_hook(lambda m,i,o,n=i: save('d%d' % (n+1), o)))
with torch.inference_mode():
    dx = est.forward(x=z, mask=mask, mu=mu, t=torch.tensor([0.0]), spks=emb, cond=conds, r=torch.tensor([0.5]))
for h in hs:
    h.remove()
print('dumps written')
