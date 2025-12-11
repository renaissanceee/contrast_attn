### VCD-baseline
1) adding noise to images and generating text based on VCD sampling →`vcd_utils/`
2) using VCD sampling in LLaVA/QwenVL  →`VCD/eval`.
3) `## cd_comment` for easy location.

To help you get started quickly, here's an example using LLaVA on how to replace the conventional sampling method with the VCD method during generation:
1. Add the following at the beginning of the start-up script:
```python
from vcd_utils.vcd_sample import evolve_vcd_sampling
evolve_vcd_sampling() # → replaces the sampling function in the transformers

## llava_llama.py
class LlavaLlamaForCausalLM → forward
prepare_inputs_for_generation_cd

## Add noise to image:
from vcd_utils.vcd_add_noise import add_diffusion_noise
image_tensor_cd = add_diffusion_noise(image_tensor, args.noise_step)
```
set the hyper in `generate` function:
```python
output_ids = model.generate(
    input_ids,
    images=image_tensor.unsqueeze(0).half().cuda(),
    images_cd=(image_tensor_cd.unsqueeze(0).half().cuda() if image_tensor_cd is not None else None),
    cd_alpha = args.cd_alpha,
    cd_beta = args.cd_beta,
    do_sample=True)
```
