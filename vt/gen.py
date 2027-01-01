import sys,os,json,time,resource,numpy as np,soundfile as sf
eng,part,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
L=json.load(open('lines.json'));x,sr=sf.read('clip.flac',dtype='float32');th=os.cpu_count();os.makedirs('out',exist_ok=True)
t=time.time()
if eng=='pocket':
  import sherpa_onnx as so
  d='model/';m=so.OfflineTtsModelConfig(num_threads=th)
  m.pocket=so.OfflineTtsPocketModelConfig(lm_flow=d+'lm_flow.int8.onnx',lm_main=d+'lm_main.int8.onnx',encoder=d+'encoder.onnx',decoder=d+'decoder.int8.onnx',text_conditioner=d+'text_conditioner.onnx',vocab_json=d+'vocab.json',token_scores_json=d+'token_scores.json')
  tts=so.OfflineTts(so.OfflineTtsConfig(model=m))
  def gen(txt,ref):
    c=so.GenerationConfig();c.reference_audio=ref.tolist();c.reference_sample_rate=sr;c.num_steps=2
    a=tts.generate(txt,c);return np.array(a.samples,dtype='float32'),a.sample_rate
else:
  import torch;torch.set_num_threads(th);_l=torch.load;torch.load=lambda *a,**k:_l(*a,**{**k,'map_location':'cpu'})
  from chatterbox.mtl_tts import ChatterboxMultilingualTTS
  m=ChatterboxMultilingualTTS.from_pretrained(device=torch.device('cpu'))
  def gen(txt,ref):
    torch.manual_seed(7);sf.write('r.wav',ref,sr)
    w=m.generate(txt,language_id='hi',audio_prompt_path='r.wav',exaggeration=0.7,cfg_weight=0.4);return w.squeeze().cpu().numpy(),m.sr
S={'engine':eng,'part':part,'cpus':th,'load_s':round(time.time()-t,1),'lines':[]}
for i,(txt,a,b,g) in enumerate(L):
  if i%n!=part:continue
  t=time.time();y,q=gen(txt,x[int(a*sr):int(b*sr)]);e=time.time()-t
  sf.write(f'out/{eng}_{i:02d}.wav',y,q);S['lines'].append({'i':i,'audio':round(len(y)/q,2),'gen':round(e,2)});print(S['lines'][-1],flush=True)
S['peak_ram_mb']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024
json.dump(S,open(f'out/{eng}_{part}.json','w'));print(S)
