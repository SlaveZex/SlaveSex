import subprocess, numpy as np, sys
from rembg import remove, new_session
from PIL import Image
W,H=720,1280
WIN=[(0.93,1.86,True),(5.53,6.46,False),(12.91,13.84,False)]
s=new_session('birefnet-general-lite'); s2=new_session('isnet-general-use')
for a,b,union in WIN:
    k=0
    while a+k/30 < b+0.02:
        t=a+k/30
        fn=f'live/m_{int(round(t*1000)):05d}.png'
        import os
        if os.path.exists(fn): k+=1; continue
        raw=subprocess.run(['ffmpeg','-v','error','-ss',f'{t:.4f}','-i','src60.mp4','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE).stdout
        im=Image.fromarray(np.frombuffer(raw,np.uint8).reshape(H,W,3))
        m=np.array(remove(im,session=s,only_mask=True))
        if union: m=np.maximum(m,np.array(remove(im,session=s2,only_mask=True)))
        Image.fromarray(m).save(f'live/m_{int(round(t*1000)):05d}.png'); k+=1
        print(t,flush=True)
