import drjit as dr
import mitsuba as mi
import numpy as np
import argparse
import exr
from optimizer import ADAM

learning_rate = 0.02
window_size = 31
iteration = 1000


def args_parser():
    parser = argparse.ArgumentParser(description='Differnetiable Rendering with hole filling')
    parser.add_argument("-t", "--type", type=str, default="ols", choices=["ols", "plane"])
    parser.add_argument("-f", "--file", type=str, default="/mitsuba/source/scenes/veach-ajar/test_param.exr")
    parser.add_argument("-m", "--mask_update", type=bool, default=False, help="True : Update when the gradient is valid (!= 0). \n \
        False : Fill the invalid gradients as 0 and update by the Adam rule (s.a. previous momentum (etc.))")
    args = parser.parse_args()
    
    for arg in vars(args):
        print(arg, getattr(args, arg))
    return args

args = args_parser()

key = 'LandscapeBSDF.brdf_0.reflectance.data'
resX = 1280
resY = 720
TRAIN_SPP           = 16
TRAIN_BACKWARD_SPP  = 16
TARGET_SPP = 16384 * 8
TEST_SPP = TARGET_SPP
VALID_SPP = 1024
MAX_DEPTH = 13

mi.set_variant('cuda_ad_rgb')

scene_path = "/mitsuba/source/scenes/veach-ajar/scene.xml"

scene = mi.load_file(scene_path, integrator='prb', resx=resX, resy=resY, max_depth=MAX_DEPTH)
prb_integrator = mi.load_dict({'type' : 'prb', 'max_depth' : MAX_DEPTH})
params = mi.traverse(scene)
param_ref = mi.TensorXf(params[key])
param_shape = np.array(params[key].shape)

target_exr = "/mitsuba/source/scenes/veach-ajar/target.exr"

image_ref = mi.Bitmap(target_exr).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32)
image_ref = mi.TensorXf(image_ref)

from PIL import Image

# img = (np.array(Image.open(args.file))) / 255.0
img = exr.read(args.file)
print(img.shape)
param_init = np.clip(img, 0.0, 1.0)
params[key] = mi.TensorXf(param_init)
params.update();


def get_elapsed_execution_time():
    ### We use the same function that was provided by parameter-space ReSTIR [chang et al. 2023] 
    hist = dr.kernel_history()
    elapsed_time = 0
    for entry in hist:
        elapsed_time += entry['execution_time']
    return elapsed_time

np.random.seed(0)
seed_f = np.random.randint(2**31)
seed_b = np.random.randint(2**31)

# [INFO] Unbiased Adam Gradient with spp=2048
def test_unbias():
    optim_adam = ADAM(lr=learning_rate, mask_updates=args.mask_update)
    optim_adam[key] = params[key]
    params.update(optim_adam)
    scene.integrator().param_name = key
    dr.set_flag(dr.JitFlag.KernelHistory, True)

    image = mi.render(scene, params, integrator = prb_integrator, spp=512, spp_grad=512, seed=seed_f, seed_grad=seed_b)
    pixel_loss = dr.square(image - image_ref)
    loss = dr.mean(pixel_loss)
    dr.backward(loss)

    grad=optim_adam.step()
    mi.util.write_bitmap("/mitsuba/source/Result/unbiased.exr", mi.Bitmap(mi.TensorXf(grad[0] * resX * resY * 3)))

# [INFO] Biased Gradeint with spp=16
def test_bias():
    optim_bias = OLS_Adam(lr=learning_rate, mask_updates=args.mask_update)
    optim_bias[key] = params[key]
    params.update(optim_bias)
    scene.integrator().param_name = key
    dr.set_flag(dr.JitFlag.KernelHistory, True)

    image = mi.render(scene, params, integrator= prb_integrator, spp=16, spp_grad=16, seed=seed_f, seed_grad=seed_b)
    pixel_loss = dr.square(image - image_ref)
    loss = dr.mean(pixel_loss)
    dr.backward(loss)

    pure_grad, new_grad, _=optim_bias.step(dr.detach(params[key]))
    optim_bias[key] = dr.clip(optim_bias[key], 0.0, 1.0)
    params.update(optim_bias)
    mi.util.write_bitmap(f"/mitsuba/source/Result/param.exr", mi.Bitmap(mi.TensorXf(params[key])))
    mi.util.write_bitmap("/mitsuba/source/Result/biased.exr", mi.Bitmap(mi.TensorXf(new_grad[0] * resX * resY * 3)))
    mi.util.write_bitmap("/mitsuba/source/Result/pure.exr", mi.Bitmap(mi.TensorXf(pure_grad[0] * resX * resY * 3)))

# test_bias()
test_unbias()