#!/usr/bin/env python3
"""
Test script to verify all components are working correctly
Run this before starting training to ensure everything is set up properly
"""

import sys
import torch
import os

def print_header(text):
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70)

def print_status(test_name, passed, details=""):
    status = "✅ PASS" if passed else "❌ FAIL"
    print(f"{status:12} | {test_name:40} {details}")

print_header("TEETH CLASSIFICATION - SETUP VERIFICATION")

all_passed = True

# 1. Python version
print("\n1. Python Environment")
py_version = sys.version_info
passed = py_version.major >= 3 and py_version.minor >= 8
print_status("Python Version", passed, f"({py_version.major}.{py_version.minor})")
all_passed = all_passed and passed

# 2. PyTorch
print("\n2. PyTorch Installation")
try:
    import torch
    torch_version = torch.__version__
    passed = True
    print_status("PyTorch", passed, f"(v{torch_version})")
except ImportError:
    print_status("PyTorch", False, "(Not installed)")
    all_passed = False

# 3. Torchvision
print("\n3. Torchvision (Pre-trained models)")
try:
    import torchvision
    tv_version = torchvision.__version__
    passed = True
    print_status("Torchvision", passed, f"(v{tv_version})")
except ImportError:
    print_status("Torchvision", False, "(Not installed)")
    all_passed = False

# 4. GPU/CUDA
print("\n4. GPU Support (Optional but Recommended)")
cuda_available = torch.cuda.is_available()
if cuda_available:
    device_name = torch.cuda.get_device_name(0)
    print_status("CUDA Available", True, f"({device_name})")
    print_status("CUDA Version", True, f"({torch.version.cuda})")
else:
    print_status("CUDA Available", False, "(CPU mode will be used)")

# 5. Streamlit
print("\n5. Streamlit (Web Interface)")
try:
    import streamlit
    st_version = streamlit.__version__
    passed = True
    print_status("Streamlit", passed, f"(v{st_version})")
except ImportError:
    print_status("Streamlit", False, "(Not installed - optional)")

# 6. Other dependencies
print("\n6. Additional Dependencies")
dependencies = {
    'PIL': 'pillow',
    'pandas': 'pandas',
    'matplotlib': 'matplotlib',
    'numpy': 'numpy'
}

for import_name, package_name in dependencies.items():
    try:
        __import__(import_name)
        print_status(f"{package_name:30}", True)
    except ImportError:
        print_status(f"{package_name:30}", False, "(Not installed)")
        all_passed = False

# 7. Project files
print("\n7. Project Structure")
project_files = {
    'config.py': 'Configuration',
    'main.py': 'Training script',
    'src/model.py': 'Model architectures',
    'src/train.py': 'Training loop',
    'src/data_loader.py': 'Data loading',
    'Teeth_Classification.ipynb': 'Jupyter notebook',
    'app.py': 'Streamlit app'
}

for filepath, description in project_files.items():
    full_path = os.path.join(os.getcwd(), filepath)
    exists = os.path.exists(full_path)
    print_status(f"{os.path.basename(filepath):30}", exists, description)
    all_passed = all_passed and exists

# 8. Data directory
print("\n8. Data Directory")
data_dir = os.path.join(os.getcwd(), 'data')
data_exists = os.path.isdir(data_dir)
if data_exists:
    subdirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    print_status("Data directory", True, f"({len(subdirs)} subdirectories)")
else:
    print_status("Data directory", False, "(data/ not found)")

# 9. Import test
print("\n9. Module Imports")
try:
    from config import Config
    config = Config()
    print_status("config.Config", True, f"(Model: {config.MODEL_ARCH})")
except Exception as e:
    print_status("config.Config", False, str(e))
    all_passed = False

try:
    from src.model import create_model
    print_status("src.model.create_model", True)
except Exception as e:
    print_status("src.model.create_model", False, str(e))
    all_passed = False

try:
    from src.data_loader import get_dataloaders
    print_status("src.data_loader.get_dataloaders", True)
except Exception as e:
    print_status("src.data_loader.get_dataloaders", False, str(e))
    all_passed = False

# 10. Model creation test
print("\n10. Model Creation Test")
try:
    from config import Config
    from src.model import create_model
    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test ResNet50
    model = create_model('resnet50', config.NUM_CLASSES)
    model.to(device)
    
    # Test forward pass with dummy input
    dummy_input = torch.randn(1, 3, config.IMAGE_SIZE[0], config.IMAGE_SIZE[1]).to(device)
    with torch.no_grad():
        output = model(dummy_input)
    
    expected_output_shape = (1, config.NUM_CLASSES)
    correct_shape = output.shape == torch.Size(expected_output_shape)
    
    print_status("ResNet50 creation", True)
    print_status("Forward pass test", correct_shape, f"(Shape: {output.shape})")
except Exception as e:
    print_status("Model creation test", False, str(e))
    all_passed = False

# Final summary
print("\n" + "="*70)

if all_passed:
    print("  ✅ ALL CHECKS PASSED - Ready to train!")
    print("\nQuick start commands:")
    print("  1. python main.py              # Train the model")
    print("  2. streamlit run app.py        # Deploy web interface")
    print("\nFor more info, see IMPLEMENTATION_SUMMARY.md")
else:
    print("  ⚠️  SOME CHECKS FAILED - See above for details")
    print("\nTo fix missing dependencies, run:")
    print("  pip install torch torchvision torchaudio")
    print("  pip install streamlit pillow pandas matplotlib numpy")

print("="*70 + "\n")

sys.exit(0 if all_passed else 1)
