# CocycleNet checkpoints

The checkpoints below are the selected CocycleNet weights included with the three benchmark configurations. Each subdirectory contains `best.pt` and a protocol with its checkpoint and data hashes, coordinate settings, training details, and selection record.

| System    | Checkpoint                                                   | Configuration                                                |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Pendulum  | [`pendulum/CocycleNet/best.pt`](pendulum/CocycleNet/best.pt) | 12 experts, 0 complex dimensions, 2 real coordinates;  |
| Lorenz-63 | [`lorenz/CocycleNet/best.pt`](lorenz/CocycleNet/best.pt)     | 60 experts, 0 complex dimensions, 3 real coordinates;  |
| KS        | [`KS/CocycleNet/best.pt`](KS/CocycleNet/best.pt)             | 500 experts, 0 complex dimensions, 128 real coordinates; |

