#!/usr/bin/env python3
"""
Improved Multi-Task SHEPHERD Training Script
Trains a unified model with Focal Loss and proper labeling for all three tasks
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
import pickle

# Memory optimization settings
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

sys.path.insert(0, '..')  # Add project_config to path

import project_config
from improved_multitask_shepherd import ImprovedMultiTaskSHEPHERD  # 개선된 모델 사용
from multitask_dataloader import create_multitask_datasets, MultiTaskDataLoader
import preprocess
from hparams import get_pretrain_hparams, get_train_hparams


def load_spl_matrix_with_memmap(spl_path, spl_shape=None):
    """
    SPL 매트릭스를 메모리 맵으로 로드
    Args:
        spl_path: SPL 매트릭스 파일 경로
        spl_shape: 매트릭스 크기 (None이면 자동으로 로드해서 확인)
    Returns:
        메모리 맵 객체
    """
    if spl_shape is None:
        # 먼저 shape을 확인 (작은 메모리 사용)
        temp_array = np.load(spl_path)
        spl_shape = temp_array.shape
        del temp_array  # 메모리 해제
        
    # 메모리 맵으로 로드 (디스크에서 직접 읽기)
    print(f"Loading SPL matrix with memory mapping: {spl_shape}")
    
    # .npy 파일을 메모리 맵으로 로드
    # numpy 파일의 헤더를 건너뛰고 데이터 부분만 매핑
    with open(spl_path, 'rb') as f:
        # numpy 파일 헤더 읽기
        version = np.lib.format.read_magic(f)
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(f)
        offset = f.tell()
    
    # 메모리 맵 생성
    gp_spl = np.memmap(spl_path, dtype=dtype, mode='r', offset=offset, shape=shape)
    
    return gp_spl


def create_spl_data(hparams):
    """SPL 데이터를 메모리 맵으로 로드"""
    if hparams['alpha'] >= 1.0:
        print("SPL disabled (alpha >= 1.0)")
        return None, None
    
    # SPL 매트릭스 파일 경로
    spl_path = hparams.get('spl')
    spl_index_path = hparams.get('spl_index')
    
    gp_spl = None
    spl_indexing_dict = None
    
    # SPL 매트릭스 로드
    if spl_path and os.path.exists(spl_path):
        try:
            print(f"Loading SPL matrix with memory mapping from: {spl_path}")
            gp_spl = load_spl_matrix_with_memmap(spl_path, spl_shape=(42680, 21610))
            print(f"✅ SPL matrix loaded successfully: {gp_spl.shape}")
        except Exception as e:
            print(f"❌ Failed to load SPL matrix: {e}")
            gp_spl = None
    else:
        print(f"❌ SPL matrix file not found or not provided: {spl_path}")
    
    # SPL 인덱스 딕셔너리 로드
    if spl_index_path and os.path.exists(spl_index_path):
        try:
            with open(spl_index_path, 'rb') as f:
                spl_indexing_dict = pickle.load(f)
            print(f"✅ SPL index dictionary loaded: {len(spl_indexing_dict)} entries")
        except Exception as e:
            print(f"❌ Failed to load SPL index dictionary: {e}")
            spl_indexing_dict = None
    else:
        print(f"❌ SPL index file not found or not provided: {spl_index_path}")
    
    return gp_spl, spl_indexing_dict


def create_spl_index_from_matrix(spl_matrix_path, output_path=None):
    """
    SPL 매트릭스에서 SPL Index 딕셔너리를 자동 생성합니다.
    
    Args:
        spl_matrix_path (str): SPL 매트릭스 파일 경로
        output_path (str): 출력할 SPL Index 파일 경로 (None이면 자동 생성)
    
    Returns:
        str: 생성된 SPL Index 파일 경로
    """
    print(f"Creating SPL Index from matrix: {spl_matrix_path}")
    
    # SPL 매트릭스 로드
    spl_matrix = np.load(spl_matrix_path)
    print(f"SPL Matrix shape: {spl_matrix.shape}")
    
    # 환자 ID를 0부터 시작하는 인덱스로 매핑
    n_patients = spl_matrix.shape[0]
    spl_index_dict = {i: i for i in range(n_patients)}
    
    # 출력 경로 설정
    if output_path is None:
        matrix_dir = Path(spl_matrix_path).parent
        # 파일명에서 _spl_matrix 부분을 제거하고 _spl_index_dict.pkl로 변경
        matrix_name = Path(spl_matrix_path).stem.replace('_spl_matrix', '')
        output_path = matrix_dir / f"{matrix_name}_spl_index_dict.pkl"
    
    # SPL Index 딕셔너리 저장
    with open(output_path, 'wb') as f:
        pickle.dump(spl_index_dict, f)
    
    print(f"SPL Index created and saved to: {output_path}")
    print(f"Index mapping: {n_patients} patients (0 to {n_patients-1})")
    
    return str(output_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Task SHEPHERD Ensemble Training")
    
    # Input files/parameters
    parser.add_argument("--edgelist", type=str, default="KG_edgelist_mask.txt", 
                       help="File with edge list")
    parser.add_argument("--node_map", type=str, default="KG_node_map_ensembl_ids.txt", 
                       help="File with node list")
    parser.add_argument('--patient_data', default="disease_simulated", type=str,
                       help='Patient data type')
    
    # Direct data file paths (optional, overrides automatic path detection)
    parser.add_argument('--train_data_path', type=str, default=None,
                       help='Direct path to training data file')
    parser.add_argument('--validation_data_path', type=str, default=None,
                       help='Direct path to validation data file')
    parser.add_argument('--test_data_path', type=str, default=None,
                       help='Direct path to test data file')
    parser.add_argument('--spl_path', type=str, default=None,
                       help='Direct path to SPL matrix file')
    parser.add_argument('--spl_index_path', type=str, default=None,
                       help='Direct path to SPL index file')
    
    # Task-specific data paths (optional, for future use)
    parser.add_argument('--causal_data_path', type=str, default=None,
                       help='Direct path to causal task specific data')
    parser.add_argument('--patient_data_path', type=str, default=None,
                       help='Direct path to patient task specific data')
    parser.add_argument('--disease_data_path', type=str, default=None,
                       help='Direct path to disease task specific data')
    
    # Checkpoint paths
    parser.add_argument('--pretrain_ckpt', type=str, required=True,
                       help='Path to pretrained node embeddings checkpoint')
    parser.add_argument('--causal_ckpt', type=str, default=None,
                       help='Path to causal gene discovery checkpoint')
    parser.add_argument('--patient_ckpt', type=str, default=None,
                       help='Path to patients-like-me checkpoint')
    parser.add_argument('--disease_ckpt', type=str, default=None,
                       help='Path to disease characterization checkpoint')
    parser.add_argument('--saved_node_embeddings_path', type=str, default='model_checkpoints/pretrain.ckpt',
                       help='Path to saved node embeddings checkpoint')
    parser.add_argument('--run_type', type=str, default='multitask',
                       choices=['causal_gene_discovery', 'disease_characterization', 'patients_like_me', 'multitask'],
                       help='Type of training run')
    
    # Training parameters
    parser.add_argument('--batch_size', default=64, type=int)  # Reasonable size for A100 GPU
    parser.add_argument('--lr', default=0.0005, type=float)  # Further increased for better learning
    parser.add_argument('--max_epochs', default=8, type=int)  # Match your previous setting
    parser.add_argument('--seed', default=33, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--sparse_sample', default=200, type=int,
                       help='Number of nodes to randomly sample from KG for sparse training')
    parser.add_argument('--upsample_cand', default=2, type=int,  # Match your previous setting
                       help='Number of times to upsample under-represented candidate genes')
    parser.add_argument('--neighbor_sampler_size', default=15, type=int,
                       help='Size of neighbor sampler for graph sampling')
    parser.add_argument('--lmbda', default=0.5, type=float,
                       help='Contribution weight for loss functions')
    parser.add_argument('--alpha', default=0.5, type=float,
                       help='Contribution weight for GP gate')
    parser.add_argument('--kappa', default=0.5, type=float,
                       help='Additional loss weight parameter')
    parser.add_argument('--n_sim_genes', default=3, type=int,
                       help='Number of similar genes to augment')
    parser.add_argument('--aug_gene_w', default=0.5, type=float,
                       help='Weight for gene augmentation')
    parser.add_argument('--aug_gene_by_deg', action='store_true',
                       help='Augment genes by degree')
    parser.add_argument('--n_transformer_layers', default=0, type=int,
                       help='Number of transformer layers')
    parser.add_argument('--n_transformer_heads', default=4, type=int,
                       help='Number of transformer heads')
    
    # Multi-task specific parameters
    parser.add_argument('--task_weighting', default='dynamic', choices=['static', 'dynamic'],
                       help='Task weighting strategy')
    parser.add_argument('--gradient_conflict_resolution', action='store_true',
                       help='Enable PCGrad for gradient conflict resolution')
    parser.add_argument('--monitor_conflicts', action='store_true',
                       help='Monitor gradient conflicts during training')
    
    # Logging and monitoring
    parser.add_argument('--use_wandb', type=bool, default=True)
    parser.add_argument('--wandb_project', default='improved-multitask-shepherd', type=str)
    parser.add_argument('--wandb_entity', default='deg-projecttt-deg', type=str)
    parser.add_argument('--log_every_n_steps', default=10, type=int)
    
    # Model saving
    parser.add_argument('--save_dir', default='checkpoints/multitask_ensemble', type=str)
    parser.add_argument('--save_top_k', default=3, type=int)
    
    # Early stopping
    parser.add_argument('--patience', default=15, type=int)
    parser.add_argument('--min_delta', default=0.001, type=float)
    
    args = parser.parse_args()
    return args


def setup_environment(args):
    """Setup training environment"""
    # Set random seeds
    pl.seed_everything(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    return device, save_dir


def load_data(args):
    """Load and preprocess data"""
    print("Loading and preprocessing data...")
    
    # Read graph data
    all_data, edge_attr_dict, nodes = preprocess.preprocess_graph(args)
    n_nodes = len(nodes["node_idx"].unique())
    print(f"Number of nodes: {n_nodes}")
    
    # Create node index mappings
    gene_phen_dis_node_idx = torch.LongTensor(
        nodes.loc[nodes['node_type'].isin(['gene/protein', 'effect/phenotype', 'disease']), 'node_idx'].values
    )
    
    nid_to_spl_dict = {
        nid: idx for idx, nid in enumerate(
            nodes[nodes["node_type"] == "gene/protein"]["node_idx"].tolist()
        )
    }
    
    return all_data, edge_attr_dict, nodes, n_nodes, gene_phen_dis_node_idx, nid_to_spl_dict


def create_datasets(args, hparams):
    """Create multi-task datasets"""
    print("Creating multi-task datasets...")
    
    # Check if direct paths are provided
    if args.train_data_path and args.validation_data_path and args.test_data_path:
        print("Using directly specified data paths:")
        hparams['train_data'] = args.train_data_path
        hparams['validation_data'] = args.validation_data_path
        hparams['test_data'] = args.test_data_path
        if args.spl_path:
            hparams['spl'] = args.spl_path
        if args.spl_index_path:
            hparams['spl_index'] = args.spl_index_path
        print(f"  Train: {hparams['train_data']}")
        print(f"  Validation: {hparams['validation_data']}")
        print(f"  Test: {hparams['test_data']}")
        
    elif args.patient_data == "disease_simulated":
        # Try different possible paths
        possible_paths = [
            '/content/drive/MyDrive/SHEPHERD/shepherd/simulated_patients/',
            '/content/drive/MyDrive/SHEPHERD/data/simulated_patients/',
            '/content/drive/MyDrive/SHEPHERD/simulated_patients/',
            '/content/drive/MyDrive/SHEPHERD/shepherd/data/simulated_patients/'
        ]
        
        # Find the correct path
        correct_path = None
        for path in possible_paths:
            test_file = f"{path}disease_split_train_sim_patients_8.9.21_kg.txt"  # Check train file instead
            if Path(test_file).exists():
                correct_path = path
                print(f"Found data files at: {correct_path}")
                break
        
        if correct_path is None:
            raise FileNotFoundError("Patient data files not found")
        
        hparams['train_data'] = f"{correct_path}disease_split_train_sim_patients_8.9.21_kg.txt"
        hparams['validation_data'] = f"{correct_path}disease_split_val_sim_patients_8.9.21_kg.txt"
        
        # Check if test file exists, otherwise use all data for testing
        test_file = f"{correct_path}disease_split_test_sim_patients_8.9.21_kg.txt"
        all_file = f"{correct_path}disease_split_all_sim_patients_8.9.21_kg.txt"
        
        if Path(test_file).exists():
            hparams['test_data'] = test_file
            print(f"✓ Using separate test file: {test_file}")
        elif Path(all_file).exists():
            hparams['test_data'] = all_file
            print(f"✓ Using all patients file for testing: {all_file}")
        else:
            raise FileNotFoundError("No test data file found")
        
        # Check if SPL files exist
        spl_file = f"{correct_path}disease_split_all_sim_patients_8.9.21_kg_spl_matrix.npy"
        spl_index_file = f"{correct_path}disease_split_all_sim_patients_8.9.21_kg_spl_index_dict.pkl"
        
        if Path(spl_file).exists():
            hparams['spl'] = spl_file
            print(f"✓ SPL matrix file found: {spl_file}")
            
            # SPL Index 파일이 없으면 자동 생성
            if not Path(spl_index_file).exists():
                print(f"⚠️  SPL index file not found, creating automatically...")
                try:
                    spl_index_file = create_spl_index_from_matrix(spl_file, spl_index_file)
                    hparams['spl_index'] = spl_index_file
                    print(f"✓ SPL index file created: {spl_index_file}")
                except Exception as e:
                    print(f"❌ Failed to create SPL index file: {e}")
                    hparams['spl_index'] = None
            else:
                hparams['spl_index'] = spl_index_file
                print(f"✓ SPL index file found: {spl_index_file}")
        else:
            print(f"❌ SPL matrix file not found: {spl_file}")
            hparams['spl'] = None
            hparams['spl_index'] = None
    
    train_dataset, val_dataset, test_dataset = create_multitask_datasets(hparams)
    
    print(f"Dataset sizes:")
    print(f"  Train: {len(train_dataset)}")
    print(f"  Validation: {len(val_dataset)}")
    print(f"  Test: {len(test_dataset)}")
    
    return train_dataset, val_dataset, test_dataset


def create_dataloaders(args, hparams, train_dataset, val_dataset, test_dataset, 
                      all_data, nid_to_spl_dict, n_nodes, gene_phen_dis_node_idx):
    """Create data loaders with SPL memory mapping"""
    print("Creating data loaders...")
    
    # Load SPL data with memory mapping
    gp_spl, spl_indexing_dict = create_spl_data(hparams)
    
    dataloader = MultiTaskDataLoader(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        all_data=all_data,
        nid_to_spl_dict=nid_to_spl_dict,
        n_nodes=n_nodes,
        gene_phen_dis_node_idx=gene_phen_dis_node_idx,
        hparams=hparams,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        # SPL 데이터 전달
        gp_spl=gp_spl,
        spl_indexing_dict=spl_indexing_dict
    )
    
    train_loader, val_loader, test_loader = dataloader.get_dataloaders()
    
    return train_loader, val_loader, test_loader


def create_ensemble_model(args, hparams, node_hparams, all_data, edge_attr_dict, n_nodes):
    """Create multi-task ensemble model"""
    print("Creating multi-task SHEPHERD ensemble model...")
    
    # Check which checkpoints are available
    available_checkpoints = []
    if args.causal_ckpt and Path(args.causal_ckpt).exists():
        available_checkpoints.append('causal')
        print(f"✓ Causal checkpoint found: {args.causal_ckpt}")
    else:
        print(f"✗ Causal checkpoint not found or not provided")
        
    if args.patient_ckpt and Path(args.patient_ckpt).exists():
        available_checkpoints.append('patient')
        print(f"✓ Patient checkpoint found: {args.patient_ckpt}")
    else:
        print(f"✗ Patient checkpoint not found or not provided")
        
    if args.disease_ckpt and Path(args.disease_ckpt).exists():
        available_checkpoints.append('disease')
        print(f"✓ Disease checkpoint found: {args.disease_ckpt}")
    else:
        print(f"✗ Disease checkpoint not found or not provided")
    
    print(f"Available checkpoints for ensemble: {available_checkpoints}")
    
    # 개선된 Multi-Task SHEPHERD 모델 사용 (Focal Loss 적용)
    model = ImprovedMultiTaskSHEPHERD(
        edge_attr_dict=edge_attr_dict,
        all_data=all_data,
        n_nodes=n_nodes,
        node_ckpt=args.pretrain_ckpt,  # pretrain checkpoint만 사용
        hparams=hparams
    )
    
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    return model


def setup_logging(args, save_dir):
    """Setup logging and callbacks"""
    callbacks = []
    
    # Model checkpointing
    checkpoint_callback = ModelCheckpoint(
        dirpath=save_dir,
        filename='ensemble-{epoch:02d}-{val/total_loss:.3f}',
        monitor='val/total_loss',
        mode='min',
        save_top_k=args.save_top_k,
        save_last=True
    )
    callbacks.append(checkpoint_callback)
    
    # Early stopping
    early_stopping = EarlyStopping(
        monitor='val/total_loss',
        mode='min',
        patience=args.patience,
        min_delta=args.min_delta,
        verbose=True
    )
    callbacks.append(early_stopping)
    
    # WandB logging
    if args.use_wandb:
        run_name = f"ensemble-{datetime.now().strftime('%m%d-%H%M')}"
        wandb_logger = WandbLogger(
            name=run_name,
            project=args.wandb_project,
            entity=args.wandb_entity,
            save_dir=save_dir,
            log_model=True
        )
    else:
        wandb_logger = None
    
    return callbacks, wandb_logger


def train_model(args, model, train_loader, val_loader, callbacks, wandb_logger, save_dir):
    """Train the multi-task ensemble model"""
    print("Starting multi-task ensemble training...")
    
    # Memory optimization settings
    torch.cuda.empty_cache()  # Clear GPU cache
    
    # Create trainer with memory optimizations
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator='auto',
        devices=1 if torch.cuda.is_available() else None,
        logger=wandb_logger,
        callbacks=callbacks,
        log_every_n_steps=args.log_every_n_steps,
        gradient_clip_val=1.0,
        accumulate_grad_batches=2,  # Gradient accumulation for memory efficiency
        deterministic=False,  # Disable deterministic for memory efficiency
        enable_progress_bar=True,
        enable_model_summary=True,
        enable_checkpointing=True,
        default_root_dir=save_dir,
        precision=16,  # Use mixed precision for memory efficiency
        strategy='auto'
    )
    
    # Train the model
    trainer.fit(model, train_loader, val_loader)
    
    return trainer


def evaluate_model(trainer, model, test_loader):
    """Evaluate the trained model"""
    print("Evaluating ensemble model...")
    
    results = trainer.test(model, test_loader)
    
    print("\nTest Results:")
    for task in ['causal', 'patient', 'disease']:
        print(f"  {task.upper()}:")
        print(f"    MRR: {results[0][f'test/{task}_mrr']:.4f}")
        print(f"    Top-1 Acc: {results[0][f'test/{task}_top1_acc']:.4f}")
        print(f"    Top-3 Acc: {results[0][f'test/{task}_top3_acc']:.4f}")
    
    return results


def save_final_results(args, model, trainer, results, save_dir):
    """Save final results and model"""
    print("Saving final results...")
    
    # Save model
    final_model_path = save_dir / "final_ensemble_model.ckpt"
    trainer.save_checkpoint(final_model_path)
    print(f"Final ensemble model saved to: {final_model_path}")
    
    # Save results
    results_path = save_dir / "ensemble_test_results.txt"
    with open(results_path, 'w') as f:
        f.write("Multi-Task SHEPHERD Ensemble Test Results\n")
        f.write("=" * 50 + "\n\n")
        
        for task in ['causal', 'patient', 'disease']:
            f.write(f"{task.upper()} TASK:\n")
            f.write(f"  MRR: {results[0][f'test/{task}_mrr']:.4f}\n")
            f.write(f"  Top-1 Accuracy: {results[0][f'test/{task}_top1_acc']:.4f}\n")
            f.write(f"  Top-3 Accuracy: {results[0][f'test/{task}_top3_acc']:.4f}\n\n")
    
    print(f"Results saved to: {results_path}")
    
    # Save task weights history
    if hasattr(model, 'monitor') and hasattr(model.monitor, 'task_weights_history'):
        weights_path = save_dir / "task_weights_history.npy"
        np.save(weights_path, np.array(model.monitor.task_weights_history))
        print(f"Task weights history saved to: {weights_path}")
    
    # Save ensemble weights history
    if hasattr(model, 'monitor') and hasattr(model.monitor, 'ensemble_weights_history'):
        ensemble_weights_path = save_dir / "ensemble_weights_history.npy"
        np.save(ensemble_weights_path, np.array(model.monitor.ensemble_weights_history))
        print(f"Ensemble weights history saved to: {ensemble_weights_path}")


def main():
    """Main training function"""
    args = parse_args()
    
    # Set WandB mode
    if args.use_wandb:
        os.environ["WANDB_MODE"] = "online"
    
    print("=" * 70)
    print("Multi-Task SHEPHERD Ensemble Training")
    print("=" * 70)
    print(f"Arguments: {vars(args)}")
    
    # Setup environment
    device, save_dir = setup_environment(args)
    
    # Load data
    all_data, edge_attr_dict, nodes, n_nodes, gene_phen_dis_node_idx, nid_to_spl_dict = load_data(args)
    
    # Get hyperparameters
    hparams = get_train_hparams(args)
    node_hparams = get_pretrain_hparams(args, combined=True)
    
    print("Train model args: ", args)
    print("Train hparams: ", hparams)
    print("node embedder args: ", args)
    print("Pretrain hparams: ", node_hparams)
    
    # Create datasets
    train_dataset, val_dataset, test_dataset = create_datasets(args, hparams)
    
    # Create data loaders (now includes SPL memory mapping)
    train_loader, val_loader, test_loader = create_dataloaders(
        args, hparams, train_dataset, val_dataset, test_dataset,
        all_data, nid_to_spl_dict, n_nodes, gene_phen_dis_node_idx
    )
    
    # Create ensemble model
    model = create_ensemble_model(args, hparams, node_hparams, all_data, edge_attr_dict, n_nodes)
    
    # Setup logging and callbacks
    callbacks, wandb_logger = setup_logging(args, save_dir)
    
    # Train model
    trainer = train_model(args, model, train_loader, val_loader, callbacks, wandb_logger, save_dir)
    
    # Evaluate model
    results = evaluate_model(trainer, model, test_loader)
    
    # Save final results
    save_final_results(args, model, trainer, results, save_dir)
    
    print("\n" + "=" * 70)
    print("Multi-Task SHEPHERD Ensemble Training Completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
