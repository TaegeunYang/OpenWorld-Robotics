import os
import glob
import argparse
import numpy as np
from tqdm import tqdm
from benchmark_dataset.frame_utils import readFlow


def evaluate(args):
    print("Start evaluation using the outputs at [%s]" % args.path)
    
    all_gt_flows = glob.glob(os.path.join(args.gt_path, "flow", "*", "*.flo"))
    all_pred_flows = glob.glob(os.path.join(args.path, "flow", "*", "*.flo"))

    all_gt_flows.sort()
    all_pred_flows.sort()

    print("Verifying sanity of the output files")
    if len(all_gt_flows) == len(all_pred_flows):
        print("[v] identical file length: %d" % len(all_gt_flows))
    else:
        print("Results having different file lengths: gt (%d), pred (%d)" % (len(all_gt_flows), len(all_pred_flows)))
        print("exiting...")
        return
    for g, p in zip(all_gt_flows, all_pred_flows):
        g_ = parse_path(g)
        p_ = parse_path(p)

        if g_ != p_:
            print("Different output detected: gt(%s), pred(%s)" % (g_, p_))
            print("exiting...")
            return
    else:
        print("[v] identical files checked: %d" % len(all_gt_flows))

    print("Evaluation start!")
    epes = []
    tqdm_ = tqdm(zip(all_gt_flows, all_pred_flows), total=len(all_gt_flows))    
    for g, p in tqdm_:
        gt_flo = readFlow(g)
        pred_flo = readFlow(p)

        epe = compute_epe(gt_flo, pred_flo)
        epes.append(epe)
        tqdm_.set_postfix({"epe": np.mean(epes)}, refresh=True)
    
    print("Evaluation end")
    print("  GT_PATH: %s" % args.gt_path)
    print("TARG_PATH: %s" % args.path)
    print("Average EPE: %.4f" % np.mean(epes))


def parse_path(path):
    dirpath, filename = os.path.split(path)
    _, scenename = os.path.split(dirpath)

    return scenename, filename


def compute_epe(gt, pred):
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    sq = np.square(gt - pred)
    epe = np.sqrt(np.sum(sq, axis=-1)).mean()

    return epe





if __name__ == "__main__":
    # Create the parser
    parser = argparse.ArgumentParser(description="Evaluation on Sintel Final")

    # Add the arguments
    parser.add_argument('path', type=str, help='Path to the outputs (contatining flow directory)')
    parser.add_argument('--gt_path', type=str, help='Path to GT (default to "benchmark_dataset/sintel_benchmark/ground-truth")', 
                        default="benchmark_dataset/sintel_benchmark/ground-truth")

    # Parse the arguments
    args = parser.parse_args()

    evaluate(args)