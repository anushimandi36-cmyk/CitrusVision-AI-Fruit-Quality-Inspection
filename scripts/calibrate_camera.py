"""Estimate camera intrinsics with real chessboard photographs (requires user-supplied photos)."""
import argparse,glob,json
from pathlib import Path
import cv2,numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--glob',required=True,help='Quoted glob for real chessboard photos');p.add_argument('--cols',type=int,default=9,help='Internal chessboard corners horizontally');p.add_argument('--rows',type=int,default=6);p.add_argument('--square-mm',type=float,default=25);p.add_argument('--out',default='results/calibration.json');args=p.parse_args()
    files=sorted(glob.glob(args.glob));obj=np.zeros((args.rows*args.cols,3),np.float32);obj[:,:2]=np.mgrid[0:args.cols,0:args.rows].T.reshape(-1,2)*args.square_mm
    objects=[];images=[];shape=None
    for f in files:
        im=cv2.imread(f);gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        ok,corners=cv2.findChessboardCorners(gray,(args.cols,args.rows))
        if ok:
            refined=cv2.cornerSubPix(gray,corners,(11,11),(-1,-1),(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,.001))
            objects.append(obj);images.append(refined);shape=gray.shape[::-1]
    if len(objects)<8:raise SystemExit(f'Only {len(objects)} valid photos; take >=8 images from different angles, with whole board visible.')
    error,camera,dist,_,_=cv2.calibrateCamera(objects,images,shape,None,None)
    result={'images_used':len(objects),'reprojection_rms_px':float(error),'camera_matrix':camera.tolist(),'distortion_coefficients':dist.ravel().tolist(),'image_size':shape}
    Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
