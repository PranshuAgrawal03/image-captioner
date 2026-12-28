# Image Caption Generator
ResNet-50 encoder + LSTM decoder with attention, trained on Flickr8k. Includes a no-attention
baseline, beam search, BLEU-4 / METEOR / CIDEr scoring, a FastAPI demo, Docker and CI.

## Files
- model.py: the neural network and beam search
- prepare.py: downloads data and reads the images
- train.py: trains a model
- evaluate.py: scores it on unseen images
- caption.py: captions one photo
- app.py: web page
- tests/, Dockerfile, .github/: testing and deployment

## Part A: train on Google Colab (free, in your browser)
1. Unzip nothing yet. Open colab.research.google.com and sign in. Click "New notebook".
2. Menu: Runtime > Change runtime type > choose a GPU > Save.
3. Click the folder icon on the left, then the upload button, and pick image-captioner.zip.
4. A "cell" is a box you type into. Press Shift+Enter to run it. Run these one per cell, in order,
   waiting for each to finish:

        !unzip -q image-captioner.zip
        %cd image-captioner
        !pip install -q -r requirements.txt
        !python prepare.py
        !python train.py --model baseline
        !python train.py --model attention
        !python evaluate.py --model baseline --beam 1
        !python evaluate.py --model baseline --beam 3
        !python evaluate.py --model attention --beam 3

5. Save your work (Colab deletes files when the session ends). Run:

        from google.colab import files
        files.download("artifacts/attention.pt")
        files.download("artifacts/baseline.pt")
        files.download("results.csv")

## Part B: run the web demo on your computer
1. Install Python 3.11 from python.org. On Windows, tick "Add python.exe to PATH".
2. Unzip image-captioner.zip. Inside the folder, create a folder named artifacts and
   put attention.pt in it.
3. Open a terminal in the folder. Windows: open the folder, type cmd in the address bar, press Enter.
   Mac: right-click the folder > New Terminal at Folder.
4. Windows:

        py -3.11 -m venv .venv
        .venv\Scripts\activate

   Mac/Linux:

        python3.11 -m venv .venv
        source .venv/bin/activate

5. Then:

        pip install -r requirements.txt
        uvicorn app:app

6. Open http://127.0.0.1:8000, choose a photo and click Describe. Press Ctrl+C to stop.

## Part C: put it on GitHub
1. Create an account at github.com and install GitHub Desktop.
2. File > Add local repository > choose this folder > "create a repository" > Publish.
3. The Actions tab runs the tests and Docker build. A green tick means they passed.

## Part D (optional): Docker
Install Docker Desktop, then on Mac/Linux:

        docker build -t captioner .
        docker run -p 8000:8000 -v "$(pwd)/artifacts:/app/artifacts" captioner

On Windows cmd, replace $(pwd) with %cd%.

## If something fails
- "No module named ...": activate the environment (step B4) and install again.
- Out of memory or very slow training: check that the GPU is selected.
- "attention.pt not found": check step B2.
- Otherwise, copy the whole error message and ask for help.
