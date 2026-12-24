import sys, numpy as np, torch
sys.path.insert(0,'/tmp/cbrepo/src')
from safetensors.torch import load_file
from chatterbox.models.s3gen import S3Gen
from chatterbox.models.s3gen.const import S3GEN_SIL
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
with torch.inference_mode():
    token = torch.concat([ref['prompt_token'], toks], dim=1)
    tokemb = s3.flow.input_embedding(token.long()) * torch.ones(1, token.shape[1], 1)
    h, masks = enc(tokemb, torch.tensor([token.shape[1]]))
pe = enc.embed.pos_enc.pe[0]           # (2T-1, 512)
print('pe', tuple(pe.shape))
pe.numpy().astype('float32').tofile(f'{OUT}_00_pos.f32')
print('row0[:6]', pe[0][:6].tolist())
print('row321[:6]', pe[321][:6].tolist())
print('row640[:6]', pe[640][:6].tolist())
