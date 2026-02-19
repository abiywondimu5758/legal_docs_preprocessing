# Setup Instructions

## Virtual Environment

A virtual environment has been created in the `venv` directory.

### Setup

1. Activate the virtual environment:
   ```bash
   source venv/bin/activate
   ```

2. Install required packages:
   ```bash
   pip install -r requirements_step1.txt
   ```

### Using the Virtual Environment

After activation, you'll see `(venv)` in your terminal prompt. You can then run:

```bash
python step1_pdf_extraction.py "Cassation Bench Decision Volumes/volume 4.pdf"
```

### Deactivating

When you're done, deactivate the virtual environment:

```bash
deactivate
```

### Note

The virtual environment should be activated each time you work on this project in a new terminal session.
