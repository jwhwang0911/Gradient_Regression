import drjit as dr
import mitsuba as mi
import numpy as np
import argparse
import os
from tqdm import tqdm

from optimizer import *
from config import *

LR = 0.05
window_size = None
iteration = 800
mi.set_variant('cuda_ad_rgb')

from integrator import *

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
        self.order = args.order
        self.win_size = args.window
        self.mask_update = args.mask_update
        self.dir = os.path.join(args.dir, args.scene, args.subdir)
        
        pass

types = ["plane", "ppoly", "polyinv", "second", "RLS", "sptfilter"]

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
    SCENE_PATH      = f"/workspace/scenes/{args.scene}/scene.xml"
    TARGET_PATH     = f"/workspace/scenes/{args.scene}/target.exr"

    match(args.scene):
        case "veach-ajar":
            SCENE_SETTING = VEACH_AJAR()
        case "tire":
            SCENE_SETTING = TIRE()
        case "Curtain":
            SCENE_SETTING = CURTAIN()
        
        case "PLANE":
            SCENE_SETTING = PLANE()
    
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

    params = mi.traverse(scene)
    param_ref = mi.TensorXf(params[SCENE_SETTING.key])
    param_shape = np.array(params[SCENE_SETTING.key].shape)
    integrator = mi.load_dict({'type' : 'prb', 
                               'max_depth': SCENE_SETTING.MAX_DEPTH })
                            #    'params' : mi.TensorXf(np.full(param_shape.tolist(), 0.0)),
                            #    'res' : param_shape,
                            #    'param_name' : SCENE_SETTING.key})

    if os.path.exists(TARGET_PATH):
        image_ref = mi.TensorXf(mi.Bitmap(TARGET_PATH).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32))
    else:
        print("[RENDER GT]")
        image_ref = render_gt(scene)
        mi.util.write_bitmap(TARGET_PATH, image_ref)
    
    # | Optimizer & Parameter Initialization
    optimizer = None
    
    beta_1 = 0.2
    beta_2 = 1 - (1-beta_1)**2
    
    match(args.type):
        case "plane":
            optimizer = ADAM(lr = LR, mask_updates=args.mask_update, beta_1=beta_1, beta_2=beta_2)
        case "sptfilter":
            optimizer = spatioAdam(lr = LR, mask_updates=args.mask_update, win_size=args.win_size, beta_1=beta_1, beta_2=beta_2)
        case "ppoly":
            optimizer = WLS_Adam(lr = LR, mask_updates=args.mask_update, order=args.order, win_size=args.win_size, beta_1=beta_1, beta_2=beta_2)
        case "polyinv":
            optimizer = InvWLSAdam(lr = LR, mask_updates=args.mask_update, order=args.order, win_size=args.win_size, beta_1=beta_1, beta_2=beta_2)
        case "second":
            optimizer = InvSecondAdam(lr = LR, mask_updates=args.mask_update, order=args.order, win_size=args.win_size, beta_1=beta_1, beta_2=beta_2)
                
        case _:
            KeyError(f"Argument --type = {args.type} is not in the type of optimizer {types}")
    
    # optimizer = mi.ad.Adam(lr = LR, mask_updates=args.mask_update)
    
    # param_init = np.random.normal(0.5, 0.1, param_shape.tolist())
    param_init = np.full(param_shape, 0.2)
    params[SCENE_SETTING.key] = mi.TensorXf(param_init)
    params.update()
    
    
    dr.enable_grad(params[SCENE_SETTING.key])    
    
    optimizer[SCENE_SETTING.key] = params[SCENE_SETTING.key]
    params.update(optimizer)
    scene.integrator().param_name = SCENE_SETTING.key
    dr.set_flag(dr.JitFlag.KernelHistory, True)
    
    
    np.random.seed(0)
    
    # | Logging
    # Scale_Correction_factor = 1
    Scale_Correction_factor = SCENE_SETTING.resX * SCENE_SETTING.resY * 3
    
    total_time_list = []
    total_time = 0
    
    os.makedirs(args.dir, exist_ok=True)
    
    
    # | Iteration Begin
    for it in range(1, iteration + 1):
        seed_f = np.random.randint(2**31)
        seed_b = np.random.randint(2**31)
        image = mi.render(scene, params, integrator=integrator,
                          spp=SCENE_SETTING.TRAIN_SPP, spp_grad=SCENE_SETTING.TRAIN_BACKWARD_SPP,
                          seed=seed_f, seed_grad=seed_b)
        
        loss = dr.mean(dr.square(image - image_ref) / (dr.square(image_ref) + 1e-2))
        dr.backward(loss)
        
        # | Before unbiased gradient & After hole filling gradient
        bf_grad, hf_grad = optimizer.step(curr_param=params[SCENE_SETTING.key] ,iteration=it)
        optimizer[SCENE_SETTING.key] = dr.clip(optimizer[SCENE_SETTING.key], 0.0, 1.0)
        
        # | Log Informations
        total_time += get_elapsed_execution_time()
        total_time_list.append(total_time)
        
        param_loss = dr.mean(dr.square(params[SCENE_SETTING.key] - param_ref))
        
        
        print(f"\r -- Iteration {it} ---- Loss {loss} ---- Param Loss {param_loss} --", end="")
        
        if it % 10 == 0 or it == 1:
            mi.util.write_bitmap(f"{args.dir}/unbias_{it}.exr", mi.Bitmap(mi.TensorXf(bf_grad[0] * Scale_Correction_factor)))
            mi.util.write_bitmap(f"{args.dir}/bias_{it}.exr", mi.Bitmap(mi.TensorXf(hf_grad[0] * Scale_Correction_factor)))
            mi.util.write_bitmap(f"{args.dir}/param_{it}.exr", mi.Bitmap(mi.TensorXf(params[SCENE_SETTING.key])))
            
        with open(f"{args.dir}/losses.txt", "w+" if it == 1 else "a+") as f:
            f.write(f"{float(str(loss)):.6f}\t{float(str(param_loss)):.6f}\t{float(str(total_time)):.6f}\n")

        
        if(it % 10 == 0 or it == 1):
            eval(it, scene)
    
    # mi.util.write_bitmap(f"{args.dir}/texture_test.exr", mi.Bitmap(integrator.prepare_texture()))
    
    params.update(optimizer)
    
    print()
    
def eval(it, scene_cfg):
    eval_path = os.path.join(args.dir, "Estimated")
    
    if not os.path.exists(eval_path):
        os.makedirs(eval_path)
        
    mi.util.write_bitmap(os.path.join(eval_path, f"final_render_{it}.exr"), render_gt(scene_cfg))



if __name__ == "__main__":
    train()
    eval("end", scene)