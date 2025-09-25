#!/usr/bin/env python3
"""
Test script to verify the project setup without requiring full PyTorch installation.
This script checks:
1. File structure
2. Basic imports (where possible without PyTorch)
3. Data directory structure
4. Configuration files
"""

import os
import sys
import json
from pathlib import Path

def test_project_structure():
    """Test if all required directories and files exist"""
    print("🔍 Testing project structure...")

    required_dirs = ['src', 'models', 'utils', 'results', 'config', 'Dataset']
    required_files = [
        'src/unet_model.py', 'src/data_loader.py', 'src/train.py', 'src/inference.py',
        'requirements.txt', 'README.md'
    ]

    missing_dirs = []
    missing_files = []

    for dir_name in required_dirs:
        if not os.path.isdir(dir_name):
            missing_dirs.append(dir_name)

    for file_name in required_files:
        if not os.path.isfile(file_name):
            missing_files.append(file_name)

    if missing_dirs:
        print(f"❌ Missing directories: {missing_dirs}")
        return False
    else:
        print("✅ All required directories found")

    if missing_files:
        print(f"❌ Missing files: {missing_files}")
        return False
    else:
        print("✅ All required files found")

    return True

def test_dataset_structure():
    """Test if dataset has correct structure"""
    print("\n🔍 Testing dataset structure...")

    dataset_path = 'Dataset'
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset directory '{dataset_path}' not found")
        return False

    required_subdirs = [
        'train/images', 'train/masks',
        'test/images', 'test/masks'
    ]

    missing_subdirs = []
    for subdir in required_subdirs:
        full_path = os.path.join(dataset_path, subdir)
        if not os.path.exists(full_path):
            missing_subdirs.append(subdir)

    if missing_subdirs:
        print(f"❌ Missing dataset subdirectories: {missing_subdirs}")
        return False

    # Count files in each directory
    train_images = len([f for f in os.listdir(os.path.join(dataset_path, 'train/images'))
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    train_masks = len([f for f in os.listdir(os.path.join(dataset_path, 'train/masks'))
                      if f.lower().endswith(('.png'))])
    test_images = len([f for f in os.listdir(os.path.join(dataset_path, 'test/images'))
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    test_masks = len([f for f in os.listdir(os.path.join(dataset_path, 'test/masks'))
                     if f.lower().endswith(('.png'))])

    print(f"✅ Dataset structure valid:")
    print(f"   Train images: {train_images}")
    print(f"   Train masks: {train_masks}")
    print(f"   Test images: {test_images}")
    print(f"   Test masks: {test_masks}")

    if train_images != train_masks:
        print(f"⚠️  Warning: Train images ({train_images}) != train masks ({train_masks})")

    if test_images != test_masks:
        print(f"⚠️  Warning: Test images ({test_images}) != test masks ({test_masks})")

    return True

def test_requirements_file():
    """Test if requirements.txt is valid"""
    print("\n🔍 Testing requirements.txt...")

    if not os.path.exists('requirements.txt'):
        print("❌ requirements.txt not found")
        return False

    try:
        with open('requirements.txt', 'r') as f:
            requirements = f.read().strip().split('\n')

        print("✅ requirements.txt found with packages:")
        for req in requirements:
            if req.strip():
                print(f"   - {req.strip()}")

        return True
    except Exception as e:
        print(f"❌ Error reading requirements.txt: {e}")
        return False

def test_readme_content():
    """Test if README.md has basic content"""
    print("\n🔍 Testing README.md...")

    if not os.path.exists('README.md'):
        print("❌ README.md not found")
        return False

    try:
        with open('README.md', 'r', encoding='utf-8') as f:
            content = f.read()

        required_sections = [
            '# Wheat Disease Segmentation',
            '## Installation & Setup',
            '## Training',
            '## Inference'
        ]

        missing_sections = []
        for section in required_sections:
            if section not in content:
                missing_sections.append(section)

        if missing_sections:
            print(f"❌ Missing sections in README: {missing_sections}")
            return False

        print("✅ README.md contains all required sections")
        return True

    except Exception as e:
        print(f"❌ Error reading README.md: {e}")
        return False

def test_python_syntax():
    """Test Python syntax of source files"""
    print("\n🔍 Testing Python syntax...")

    python_files = [
        'src/unet_model.py',
        'src/data_loader.py',
        'src/train.py',
        'src/inference.py'
    ]

    syntax_errors = []

    for py_file in python_files:
        if not os.path.exists(py_file):
            syntax_errors.append(f"{py_file}: File not found")
            continue

        try:
            with open(py_file, 'r', encoding='utf-8') as f:
                code = f.read()

            # Basic syntax check by trying to compile
            compile(code, py_file, 'exec')
            print(f"✅ {py_file}: Syntax OK")

        except SyntaxError as e:
            syntax_errors.append(f"{py_file}: {e}")
            print(f"❌ {py_file}: Syntax error - {e}")
        except Exception as e:
            syntax_errors.append(f"{py_file}: {e}")
            print(f"❌ {py_file}: Error - {e}")

    if syntax_errors:
        print(f"\n❌ Found {len(syntax_errors)} syntax errors")
        return False

    print("✅ All Python files have valid syntax")
    return True

def create_sample_config():
    """Create a sample configuration file"""
    print("\n🔧 Creating sample configuration...")

    config = {
        'data_dir': 'Dataset',
        'batch_size': 4,
        'img_size': 256,
        'learning_rate': 1e-4,
        'num_epochs': 1,  # For testing
        'patience': 10,
        'model_save_dir': 'models',
        'results_dir': 'results'
    }

    config_path = 'config/train_config.json'
    os.makedirs('config', exist_ok=True)

    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    print(f"✅ Sample config saved to {config_path}")
    return True

def main():
    """Run all tests"""
    print("🚀 Wheat Disease Segmentation - Project Setup Test")
    print("=" * 60)

    tests = [
        test_project_structure,
        test_dataset_structure,
        test_requirements_file,
        test_readme_content,
        test_python_syntax,
        create_sample_config
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test {test.__name__} failed with exception: {e}")

    print("\n" + "=" * 60)
    print(f"📊 Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! Project is ready for training.")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Train the model: python src/train.py")
        print("3. Run inference: python src/inference.py --model_path models/best_model.pth --image_path path/to/image.jpg")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")

    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
