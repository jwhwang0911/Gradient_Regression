import drjit as dr
import mitsuba as mi
import numpy as np
import argparse
import os
from tqdm import tqdm

from optimizer import *
from config import *


LR = 0.02
window_size = None
iteration = 400
mi.set_variant('cuda_ad_rgb')


# | Measure Time
def get_elapsed_execution_time():
    ### We use the same function that was provided by parameter-space ReSTIR [chang et al. 2023] 
    hist = dr.kernel_history()
    elapsed_time = 0
    for entry in hist:
        elapsed_time += entry['execution_time']
    return elapsed_time

class ARGS:
    def __init__(self, args):
        self.spps = args.spps
        self.type = args.type
        self.scene = args.scene
        self.order = args.order
        self.win_size = args.window
        self.mask_update = args.mask_update
        self.dir = os.path.join(args.dir, args.scene, args.subdir)
        
        pass

types = ["plane", "ppoly", "polyinv", "second"]

# | ARGS parser
def args_parser():
    parser = argparse.ArgumentParser(description='Differnetiable Rendering with hole filling')
    parser.add_argument("-s", "--spps", type=int, default=16)
    parser.add_argument("-d", "--dir", type=str, required=True)
    parser.add_argument("-c", "--subdir", type=str, required=True)
    parser.add_argument("--scene", type=str, required=True)
    parser.add_argument("-t", "--type", type=str, default="ols", choices=types)
    parser.add_argument("-w", "--window", type=int, default=31)
    parser.add_argument("-o", "--order", type=int, default=1)
    parser.add_argument("-m", "--mask_update", type=bool, default=False, help="True : Update when the gradient is valid (!= 0). \n \
        False : Fill the invalid gradients as 0 and update by the Adam rule (s.a. previous momentum (etc.))")
    args = parser.parse_args()
    
    for arg in vars(args):
        print(arg,"\t",getattr(args, arg))
    
    SCENE_SETTING : SCENE_CONFIG = None
    SCENE_PATH      = f"/mitsuba/scenes/{args.scene}/scene.xml"
    TARGET_PATH     = f"/mitsuba/scenes/{args.scene}/target.exr"

    match(args.scene):
        case "veach-ajar":
            SCENE_SETTING = VEACH_AJAR()
        case "tire":
            SCENE_SETTING = TIRE()
    
    SCENE_SETTING.setSpps(args.spps, args.spps)
    
    return ARGS(args), SCENE_SETTING, SCENE_PATH, TARGET_PATH

args, SCENE_SETTING, SCENE_PATH, TARGET_PATH = args_parser()

# | Create Directory if not exist
if not os.path.exists(args.dir):
    print(f"####### Constructing {args.dir} ########")
    os.makedirs(args.dir)

scene = mi.load_file(SCENE_PATH, integrator='prb', resx=SCENE_SETTING.resX, resy=SCENE_SETTING.resY, max_depth=SCENE_SETTING.MAX_DEPTH)

def render_gt(scene):
    num_render = int(SCENE_SETTING.TEST_SPP / 512)
    image = dr.zeros(mi.TensorXf, (SCENE_SETTING.resY, SCENE_SETTING.resX, 3))
    for i in tqdm(range(0, num_render)):
        image_sub = mi.render(scene, spp=512, seed = i)
        image += image_sub
    image /= num_render
    return image

def train():
    # | Scene Initialization

    integrator = mi.load_dict({'type' : 'prb', 'max_depth': SCENE_SETTING.MAX_DEPTH})
    params = mi.traverse(scene)
    param_ref = mi.TensorXf(params[SCENE_SETTING.key])
    param_shape = np.array(params[SCENE_SETTING.key].shape)

    if os.path.exists(TARGET_PATH):
        image_ref = mi.TensorXf(mi.Bitmap(TARGET_PATH).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32))
    else:
        print("[RENDER GT]")
        image_ref = render_gt(scene)
        mi.util.write_bitmap(TARGET_PATH, image_ref)
    
    # | Optimizer & Parameter Initialization
    optimizer = None
    
    match(args.type):
        case "plane":
            optimizer = ADAM(lr = LR, mask_updates=args.mask_update)

        case "ppoly":
            optimizer = WLS_Adam(lr = LR, mask_updates=args.mask_update, order=args.order, win_size=args.win_size)
        case "polyinv":
            optimizer = InvWLSAdam(lr = LR, mask_updates=args.mask_update, order=args.order, win_size=args.win_size)
        case "second":
            optimizer = InvSecondAdam(lr = LR, mask_updates=args.mask_update, order=args.order, win_size=args.win_size)
                
        case _:
            KeyError(f"Argument --type = {args.type} is not in the type of optimizer {types}")
    
    param_init = np.full(param_shape.tolist(), 0.5)
    params[SCENE_SETTING.key] = mi.TensorXf(param_init)
    params.update()
        
    optimizer[SCENE_SETTING.key] = params[SCENE_SETTING.key]
    params.update(optimizer)
    scene.integrator().param_name = SCENE_SETTING.key
    dr.set_flag(dr.JitFlag.KernelHistory, True)
    
    
    np.random.seed(0)
    
    # | Logging
    # Scale_Correction_factor = 1
    
    total_time_list = []
    total_time = 0
    
    os.makedirs(args.dir, exist_ok=True)
    
    num_render = int(SCENE_SETTING.TEST_SPP / 512)
    
    # Scale_Correction_factor = SCENE_SETTING.resX * SCENE_SETTING.resY * 3 
    Scale_Correction_factor = SCENE_SETTING.resX * SCENE_SETTING.resY * 3 / num_render
    
    accGrad = None
    
    # | Iteration Begin
    for it in tqdm(range(1, num_render + 1)):
        seed_f = np.random.randint(2**31)
        seed_b = np.random.randint(2**31)
        image = mi.render(scene, params, integrator=integrator,
                          spp=512, spp_grad=512,
                          seed=seed_f, seed_grad=seed_b)
        
        pixel_loss = dr.square(image - image_ref)
        loss = dr.mean(pixel_loss)
        dr.backward(loss)
        
        # | Before unbiased gradient & After hole filling gradient
        # TODO : After writing paper, delete the logging gradients
        bf_grad, hf_grad = optimizer.step()
        if not it == 1:
            accGrad += bf_grad[0]
        else :
            accGrad = bf_grad[0]
        
    mi.util.write_bitmap(f"/mitsuba/result/{args.scene}/unbiased.exr", mi.Bitmap(mi.TensorXf(accGrad * Scale_Correction_factor)))
    
    params.update(optimizer)
    
    print()
    
def eval():
    eval_path = os.path.join(args.dir, "Estimated")
    
    if not os.path.exists(eval_path):
        os.makedirs(eval_path)
        
    mi.util.write_bitmap(os.path.join(eval_path, "final_render.exr"), render_gt(scene))



if __name__ == "__main__":
    train()
    # eval()