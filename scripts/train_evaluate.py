"""Train a supervised image classifier on SYNTHETIC images only, report held-out synthetic metrics."""
import argparse, csv, json
from pathlib import Path
import cv2,joblib,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

def features(path):
    im=cv2.imread(str(path))
    if im is None:raise FileNotFoundError(path)
    im=cv2.resize(im,(96,96))
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    # Patchwise color and texture preserve the localisation of small fruit blemishes.
    f=[]
    for y in range(0,96,16):
        for x in range(0,96,16):
            patch=hsv[y:y+16,x:x+16]
            for c in range(3):
                a=patch[:,:,c].astype(float)
                f.extend([float(a.mean()),float(a.std()),float(np.percentile(a,15))])
    return np.array(f,dtype=np.float32)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--out',default='results');args=p.parse_args()
    data=Path(args.data);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    with (data/'annotations.csv').open() as f: rows=list(csv.DictReader(f))
    splits={}
    for split in ('train','test'):
        sub=[r for r in rows if r['split']==split]
        X=np.stack([features(data/r['file']) for r in sub]);y=np.array([r['label'] for r in sub]);splits[split]=(X,y)
    model=HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=13,l2_regularization=1,random_state=17)
    model.fit(*splits['train'])
    X,y=splits['test'];pred=model.predict(X)
    report=classification_report(y,pred,output_dict=True,zero_division=0)
    output={'scope':'Held-out 2D synthetic images, NOT real-world validation','accuracy':float(accuracy_score(y,pred)), 'samples':len(y),'class_report':report,'confusion_matrix_labels':['acceptable','defective'],'confusion_matrix':confusion_matrix(y,pred,labels=['acceptable','defective']).tolist()}
    joblib.dump(model,out/'classifier.joblib');(out/'metrics.json').write_text(json.dumps(output,indent=2))
    print(json.dumps(output,indent=2))
if __name__=='__main__':main()
