"""CPU PyTorch illustration of integer partial sums and their scales."""

import torch


def main():
    # int64 keeps this small CPU oracle apart from hardware accumulator limits.
    activation_codes = torch.tensor([[3, -2, 1], [-1, 4, 2]], dtype=torch.int64)
    weight_codes = torch.tensor([[2, 1], [1, -3], [-4, 2]], dtype=torch.int64)
    weight_scale = torch.tensor([0.125, 0.25], dtype=torch.float64)
    token_scale = torch.tensor([[0.5], [0.25]], dtype=torch.float64)
    integer_sum = activation_codes @ weight_codes
    output = token_scale * integer_sum * weight_scale
    torch.testing.assert_close(integer_sum, torch.tensor([[0, 11], [-6, -9]]))
    torch.testing.assert_close(output, torch.tensor([[0, 1.375], [-0.1875, -0.5625]],
                                                    dtype=torch.float64), rtol=0, atol=0)

    # Blocks cover K=[0,2) and [2,3). The last group contains one element.
    activation_scale = torch.tensor([[0.5, 2.0], [0.25, 1.0]], dtype=torch.float64)
    partials = torch.stack(
        (activation_codes[:, :2] @ weight_codes[:2], activation_codes[:, 2:] @ weight_codes[2:]),
        dim=-1,
    )
    block_output = (partials * activation_scale[:, None, :]).sum(dim=-1) * weight_scale
    expanded_scale = activation_scale[:, [0, 0, 1]]
    dequantized = (activation_codes * expanded_scale) @ (weight_codes * weight_scale)
    torch.testing.assert_close(block_output, dequantized, rtol=0, atol=0)
    print(f"integer_sum={integer_sum.tolist()}")
    print(f"per_token={output.tolist()}")
    print(f"per_block={block_output.tolist()}")


if __name__ == "__main__":
    main()
