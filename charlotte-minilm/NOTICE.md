# Investor guidance browser model

The model and browser runtime are vendored from the locally supplied CURiOS Beyond Earth project. The worker loads these files from the same site and runs the guidance matcher in the student’s browser.

- [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2) is the quantized ONNX conversion of [Sentence Transformers’ embedding model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). [Apache 2.0 license](licenses/all-MiniLM-L6-v2.txt)
- [Transformers.js 3.8.1](https://github.com/huggingface/transformers.js/tree/3.8.1) supplies the browser bundle. [Apache 2.0 license](licenses/transformers.txt)
- [ONNX Runtime Web 1.22.0-dev.20250409-89f8206ba4](https://github.com/microsoft/onnxruntime/tree/89f8206ba4f1c22c39e0297fb55272e8ce8cd7d0) supplies the JavaScript and WebAssembly inference runtime. [MIT license](licenses/onnx-runtime.txt)
- [Hugging Face Jinja 0.5.11](https://github.com/huggingface/huggingface.js/tree/main/packages/jinja) is included in the Transformers.js bundle. [MIT license](licenses/jinja.txt)
