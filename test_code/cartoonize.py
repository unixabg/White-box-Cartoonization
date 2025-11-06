import os
import cv2
import numpy as np
import tensorflow as tf
tf.compat.v1.disable_eager_execution()
import network
import guided_filter
from tqdm import tqdm

# --- add near the top of the file (after imports) ---
from pathlib import Path
import sys
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def resize_crop(image):
    h, w, c = np.shape(image)
    if min(h, w) > 720:
        if h > w:
            h, w = int(720*h/w), 720
        else:
            h, w = 720, int(720*w/h)
    image = cv2.resize(image, (w, h),
                       interpolation=cv2.INTER_AREA)
    h, w = (h//8)*8, (w//8)*8
    image = image[:h, :w, :]
    return image
    

def cartoonize(load_folder, save_folder, model_path):
    input_photo = tf.compat.v1.placeholder(tf.float32, [1, None, None, 3])
    network_out = network.unet_generator(input_photo)
    final_out = guided_filter.guided_filter(input_photo, network_out, r=1, eps=5e-3)

    all_vars = tf.compat.v1.trainable_variables()
    gene_vars = [var for var in all_vars if 'generator' in var.name]
    saver = tf.compat.v1.train.Saver(var_list=gene_vars)
    
    config = tf.compat.v1.ConfigProto()
    config.gpu_options.allow_growth = True
    sess = tf.compat.v1.Session(config=config)

    sess.run(tf.compat.v1.global_variables_initializer())
    saver.restore(sess, tf.train.latest_checkpoint(model_path))
    name_list = os.listdir(load_folder)
    for name in tqdm(name_list):
        try:
            load_path = os.path.join(load_folder, name)
            save_path = os.path.join(save_folder, name)
            image = cv2.imread(load_path)
            image = resize_crop(image)
            batch_image = image.astype(np.float32)/127.5 - 1
            batch_image = np.expand_dims(batch_image, axis=0)
            output = sess.run(final_out, feed_dict={input_photo: batch_image})
            output = (np.squeeze(output)+1)*127.5
            output = np.clip(output, 0, 255).astype(np.uint8)
            cv2.imwrite(save_path, output)
        except:
            print('cartoonize {} failed'.format(load_path))


    

# --- improve location passing ---
if __name__ == "__main__":
    import argparse, os

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir",  default=None, help="Folder with input images")
    parser.add_argument("--output_dir", default=None, help="Folder to write cartoonized images")
    parser.add_argument("--model_path", default=None, help="TF1 checkpoint dir or prefix")

    args = parser.parse_args()

    # Defaults live next to this script so it works no matter your CWD
    default_model = SCRIPT_DIR / "saved_models"
    default_input = SCRIPT_DIR / "test_images"
    default_output = SCRIPT_DIR / "cartoonized_images"

    # If user passed a value, resolve it against the *current* working dir for intuitive CLI behavior.
    model_path  = Path(args.model_path).expanduser()  if args.model_path  else default_model
    load_folder = Path(args.input_dir).expanduser()   if args.input_dir   else default_input
    save_folder = Path(args.output_dir).expanduser()  if args.output_dir  else default_output

    if not save_folder.exists():
        save_folder.mkdir(parents=True, exist_ok=True)

    # (Optional) helpful checks:
    if not load_folder.exists():
        raise FileNotFoundError(f"--input_dir not found: {load_folder}")
    if not model_path.exists():
        raise FileNotFoundError(f"--model_path not found: {model_path}")

    cartoonize(str(load_folder), str(save_folder), str(model_path))
    

    
