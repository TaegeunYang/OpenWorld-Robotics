import sys
sys.path.append('core')

import argparse
import os
import cv2
import glob
import numpy as np
import torch
from PIL import Image

from raft import RAFT
from utils import flow_viz
from utils.utils import InputPadder

from utils.frame_utils import writeFlow
from tqdm import tqdm



DEVICE = 'cuda'

def load_image(imfile):
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(DEVICE)


def viz(img, flo, path):
    img = img[0].permute(1,2,0).cpu().numpy()
    flo = flo[0].permute(1,2,0).cpu().numpy()
    
    # map flow to rgb image
    flo = flow_viz.flow_to_image(flo)
    img_flo = np.concatenate([img, flo], axis=0)

    # import matplotlib.pyplot as plt
    # plt.imshow(img_flo / 255.0)
    # plt.show()

    cv2.imwrite(path, img_flo[:, :, [2,1,0]])


def demo(args):
    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(torch.load(args.model))

    model = model.module
    model.to(DEVICE)
    model.eval()

    with torch.no_grad():
        images = glob.glob(os.path.join(args.path, "frame", "*", "*.png"))
        
        images = sorted(images)

        os.makedirs(args.result_path, exist_ok=True)
        
        tqdm_ = tqdm(list(zip(images[:-1], images[1:])))
        for imfile1, imfile2 in tqdm_:
            i1 = parse_path(imfile1)
            i2 = parse_path(imfile2)

            if i1[0] != i2[0]:
                continue
            scene = i1[0]
            tqdm_.set_postfix({"scene": scene, "proc": i1[1]}, refresh=True)


            output_scene_path = os.path.join(args.result_path, 'flow', scene)
            output_vis_path = os.path.join(args.result_path, 'vis', scene)
            os.makedirs(output_scene_path, exist_ok=True)
            os.makedirs(output_vis_path, exist_ok=True)

            filename = i1[1]
            framename = os.path.splitext(filename)[0]
            output_flow_path = os.path.join(output_scene_path, framename + '.flo')
            output_flowvis_path = os.path.join(output_vis_path, framename + '.png')

            image1 = load_image(imfile1)
            image2 = load_image(imfile2)

            padder = InputPadder(image1.shape)
            image1, image2 = padder.pad(image1, image2)

            flow_low, flow_up = model(image1, image2, iters=20, test_mode=True)

            image1 = padder.unpad(image1)
            flow_up = padder.unpad(flow_up)

            viz(image1, flow_up, output_flowvis_path)
            writeFlow(output_flow_path, flow_up[0].permute(1,2,0).cpu().numpy())

def parse_path(path):
    dirpath, filename = os.path.split(path)
    _, scenename = os.path.split(dirpath)

    return scenename, filename

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help="restore checkpoint")
    parser.add_argument('--path', help="dataset for evaluation")
    parser.add_argument('--result_path', help="save result to")
    parser.add_argument('--small', action='store_true', help='use small model')
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--alternate_corr', action='store_true', help='use efficent correlation implementation')
    args = parser.parse_args()

    demo(args)
