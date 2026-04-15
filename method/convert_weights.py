#!/usr/bin/env python3
"""
Convert unet model weights from pickle-in-zip format to safetensors format.
This is needed because diffusers tries safetensors first, fails with "no file named
diffusion_pytorch_model.safetensors", then falls back to pickle which has a
persistent id header that newer PyTorch/diffusers versions can't handle.

This script extracts the pickle zip, loads the state dict, and saves as safetensors.
"""
import os
import sys
import zipfile
import pickle
import tempfile
import shutil

def convert_pickle_zip_to_safetensors(pickle_zip_path: str, output_path: str):
    """Extract state dict from pickle-in-zip and save as safetensors."""
    print(f"Converting: {pickle_zip_path}")
    print(f"  -> {output_path}")

    # Read pickle from zip
    with zipfile.ZipFile(pickle_zip_path, 'r') as z:
        pkl_data = z.read('archive/data.pkl')

    # Create a custom persistent load function
    import io
    import numpy as np
    import torch

    storage_mappings = {}
    storage_counter = [0]

    def persistent_load(saved_id, elements):
        typ, data, pos, size = saved_id
        if typ == 'storage':
            # Create a simple storage
            dtype = elements[pos]
            storage = torch.storage.TypedStorage(
                dtype=torch.dtype(dtype) if isinstance(dtype, int) else dtype,
                device='cpu'
            )
            key = f"storage_{storage_counter[0]}"
            storage_counter[0] += 1
            storage_mappings[key] = (storage, size)
            return storage
        elif typ == 'nested_storage':
            storages = elements[pos]
            return storages
        else:
            raise RuntimeError(f"Unknown persistent load type: {typ}")

    # Load with custom persistent_load
    io_stream = io.BytesIO(pkl_data)
    state_dict = pickle.load(io_stream, persistent_load=persistent_load)

    print(f"  Loaded state dict with {len(state_dict)} keys")
    print(f"  Sample keys: {list(state_dict.keys())[:3]}")

    # Save as safetensors
    import safetensors.torch
    safetensors.torch.save_file(state_dict, output_path)
    print(f"  Saved as safetensors ({os.path.getsize(output_path)} bytes)")

def main():
    hub_dir = "/home/user/data/downloads/hf_cache/hub/models--Manojb--stable-diffusion-2-1-base/snapshots/0094d483a120f3f33dafbd187ea4aa60d10de75c"

    # Convert unet (pickle zip -> safetensors)
    unet_src = os.path.join(hub_dir, "unet/diffusion_pytorch_model.bin")
    unet_dst = os.path.join(hub_dir, "unet/diffusion_pytorch_model.safetensors")
    if os.path.exists(unet_src) and not os.path.exists(unet_dst):
        convert_pickle_zip_to_safetensors(unet_src, unet_dst)
    elif os.path.exists(unet_dst):
        print(f"Unet safetensors already exists: {unet_dst} ({os.path.getsize(unet_dst)} bytes)")
    else:
        print(f"Unet source not found: {unet_src}")
        sys.exit(1)

    print("\nConversion complete!")
    print("Files ready:")
    for subdir in ['unet', 'vae', 'text_encoder']:
        path = os.path.join(hub_dir, subdir)
        if os.path.exists(path):
            files = os.listdir(path)
            print(f"  {subdir}: {files}")

if __name__ == '__main__':
    main()
