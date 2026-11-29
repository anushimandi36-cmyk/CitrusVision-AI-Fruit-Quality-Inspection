"""Generate a procedurally rendered 2D synthetic citrus quality dataset.
Labels and bounding boxes are generated automatically; no real fruit photos are used.
"""
import argparse, csv, random
from pathlib import Path
import cv2
import numpy as np


def make_image(rng, label, size=192):
    # Vary fruit position, scale, illumination, hue, occlusion and background independently.
    background = rng.integers(33, 86, size=3).astype(np.uint8)
    img = np.full((size, size, 3), background, dtype=np.uint8)
    noise = rng.normal(0, 7, img.shape)
    img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)
    radius = int(rng.integers(42, 67))
    x = int(rng.integers(radius + 5, size - radius - 4))
    y = int(rng.integers(radius + 5, size - radius - 4))
    cv2.circle(img, (x+6,y+8), radius+1, (25,30,35), -1, cv2.LINE_AA)
    yy,xx = np.ogrid[:size,:size]
    dsq = (xx-x)**2 + (yy-y)**2
    mask = dsq <= radius**2
    # BGR fruit hue range, specular shading and variation.
    base = np.array([rng.uniform(7,30),rng.uniform(110,190),rng.uniform(185,245)])
    sphere = np.sqrt(np.clip(1 - dsq / (radius*radius), 0, 1))
    shade = np.clip(0.48 + 0.6*sphere + (x-xx)/radius*0.13, 0.15,1.3)
    for c in range(3):
        img[:,:,c][mask] = np.clip(base[c]*shade[mask] + rng.normal(0,6,np.sum(mask)), 0, 255).astype(np.uint8)
    cv2.circle(img,(x-int(radius*.28),y-int(radius*.30)),max(3,radius//10),(95,196,246),-1,cv2.LINE_AA)
    if label == 'defective':
        # Spatial brown blemishes; avoids a simple global color shortcut.
        for _ in range(int(rng.integers(2,6))):
            angle=float(rng.uniform(0,2*np.pi)); r=float(rng.uniform(0, radius*.56))
            px=int(x+r*np.cos(angle)); py=int(y+r*np.sin(angle))
            ax=int(rng.integers(6,14)); ay=int(rng.integers(5,12))
            cv2.ellipse(img,(px,py),(ax,ay),int(rng.integers(0,180)),0,360,(int(rng.integers(20,55)),int(rng.integers(45,85)),int(rng.integers(65,110))),-1,cv2.LINE_AA)
    # Vary overall exposure after blemish painting.
    img=np.clip(img.astype(float)*float(rng.uniform(.85,1.13)),0,255).astype(np.uint8)
    return img, (x-radius,y-radius,x+radius,y+radius)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='data');p.add_argument('--per-class',type=int,default=250);p.add_argument('--seed',type=int,default=42);args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    records=[]
    for split,n,seed in [('train',args.per_class,args.seed),('test',max(40,args.per_class//4),args.seed+9237)]:
        rng=np.random.default_rng(seed)
        for label in ('acceptable','defective'):
            (out/split/label).mkdir(parents=True,exist_ok=True)
            for i in range(n):
                im,bbox=make_image(rng,label)
                fn=f'{split}/{label}/{i:04d}.png';cv2.imwrite(str(out/fn),im)
                records.append([fn,split,label,*bbox])
    with (out/'annotations.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['file','split','label','x_min','y_min','x_max','y_max']);w.writerows(records)
    print('Created',len(records),'images in',out,'with bounding-box annotations. Data is synthetic only.')
if __name__=='__main__':main()
