# ROCm-GNN-Fraud: Multi-Hop Transaction Graph Neural Network Engine

Scalable Graph Neural Network (GNN) Engine for Financial Fraud & Anti-Money Laundering on AMD Instinct

## Architecture Overview
Graph Convolutional Network (GCN) and Graph Attention Network (GAT) targeting billion-edge financial graphs on AMD ROCm.

## AMD ROCm Hardware Integration
Engineered specifically to maximize compute throughput on AMD Instinct (MI210, MI250, MI300X) and Radeon GPUs utilizing PyTorch HIP:
- Native FP16 / BF16 mixed-precision pipeline
- Optimized memory transfer bypassing CPU host overhead
- Containerized deployment ready for ROCm 6.x

## Quick Start
```bash
git clone https://github.com/ctrlalt656-sketch/rocm-gnn-fraud.git
cd rocm-gnn-fraud
pip install -r requirements.txt
python benchmark.py
```

## Docker Execution
```bash
docker build -t rocm-gnn-fraud .
docker run --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined rocm-gnn-fraud
```

## License
MIT License. Maintained by ctrlalt656-sketch.
