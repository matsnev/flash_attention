# Flash Attention implemented as a Triton kernel

The algorithm and the code loosely follow the Flash Attention II paper. 

Files:

*   flash_attention.py: source code

The library contains separate drivers for the forward and the backward passes and the corresponding kernels for each. 

Notable nuances:

*   (Main constraint) The tiles are assumed to be square and powers of 2.
*   Backward pass is done in one kernel invocation to save on loading (although my tests on GTX2060 show that the savings are miniscule here).
*   Works with different `dtype`s, but the hardware and the library has to support them in build configuration.
*   Can use standard causal masking or no mask at all (in the former case, we skip trivial tiles and get significan speedup).
*   To optimize for speed, exponentiation is done in two steps using base-2 trampoline, can be improved further if the `L` parameter is kept scaled with log2, but I decided against it because is is decoupled between the forward and the backward passes and then the intermediate vector would not be compatible with other Flash Attention implementations.
*   Space dimension scaling factor is computed in the trampoline, because some Triton kernels are missing some math library capabilities. 
*   Configured with some basic autotune parameters; make sure to adjust them as new cards keep coming!
