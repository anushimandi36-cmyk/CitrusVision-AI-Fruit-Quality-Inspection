"""Demo: classification + naive object location (NOT trained object detection)."""
import argparse
from pathlib import Path
import cv2,joblib,numpy as np
from train_evaluate import features

def main():
    p=argparse.ArgumentParser();p.add_argument('--image',required=True);p.add_argument('--model',default='results/classifier.joblib');p.add_argument('--out',default='results/prediction.png');args=p.parse_args()
    model=joblib.load(args.model);label=model.predict(features(Path(args.image))[None,:])[0]
    im=cv2.imread(args.image);hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    # This heuristic locates an orange-colored foreground object, not a learned detector.
    mask=cv2.inRange(hsv,np.array([0,75,65],dtype=np.uint8),np.array([30,255,255],dtype=np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c=max(contours,key=cv2.contourArea);x,y,w,h=cv2.boundingRect(c)
        cv2.rectangle(im,(x,y),(x+w,y+h),(255,255,255),2)
    cv2.putText(im,label,(5,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
    Path(args.out).parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(args.out,im)
    print('Predicted:',label,'; wrote:',args.out)
if __name__=='__main__':main()
