import torch

class QuantizeSTE(torch.autograd.Function):

    @staticmethod
    def forward(ctx, w):
        ctx.save_for_backward(w)
        return torch.where(
            w>=0,
            torch.tensor(1.0, device = w.device, dtype = w.dtype),
            torch.tensor(-1.0, device = w.device, dtype = w.dtype))

    @staticmethod
    def backward(ctx, *grad_output):
        (grad_output,) = grad_output
        (w,) = ctx.saved_tensors
        mask = (torch.abs(w) <= 1.0).to(grad_output.dtype)
        return grad_output * mask

def binarize_activations(w):
    return QuantizeSTE.apply(w)

