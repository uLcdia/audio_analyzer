/m/d/s/audio_analyzer (master)> tree .
.
├── audio_analyzer
│   ├── compressed
│   │   ├── comprehensive_extractor.py
│   │   ├── compressed_rhythm.py
│   │   ├── compressed_spectral.py
│   │   ├── examples.py
│   │   ├── feature_quantizer.py
│   │   ├── __init__.py
│   │   ├── __pycache__
│   │   ├── README.md
│   │   └── temporal_compressor.py
│   ├── rhythm
│   │   ├── fourier_tempogram.py
│   │   ├── __pycache__
│   │   ├── tempogram.py
│   │   ├── tempogram_ratio.py
│   │   └── tempo.py
│   ├── spectral
│   │   ├── chroma.py
│   │   ├── melspectrogram.py
│   │   ├── mfcc.py
│   │   ├── poly_features.py
│   │   ├── __pycache__
│   │   ├── rms.py
│   │   ├── spectral.py
│   │   ├── tonnetz.py
│   │   └── zero_crossing_rate.py
│   └── tools
│       ├── load.py
│       └── __pycache__
├── audio_features.py
├── DefenseDoc.md
├── DefenseDoc_zh-cn.md
├── document.pdf
├── document_zh-cn.pdf
├── extra
│   ├── doc.bak
│   ├── docs
│   │   ├── compressed.md
│   │   ├── instruction.md
│   │   ├── outputs.md
│   │   ├── rhythm.md
│   │   ├── root.md
│   │   └── spectral.md
│   ├── music
│   │   ├── full
... /* unorganized, full music repo */
│   │   ├── main
... /* 301 main tracks */
│   │   └── test
... /* personal test tracks */
│   └── output
│       ├── features
│       │   ├── main
│       │   │   ├── 10 Hz Alpha Waterfall (Extended Version).json
│       │   │   ├── 10m.json
│       │   │   ├── 4u.json
│       │   │   ├── A Change Of Heart.json
│       │   │   ├── Afterlight.json
... /* 301 main track features */
│       │   └── test
... /* personal test track features */
│       ├── features_and_similarity.zip
│       ├── similarity
│       │   ├── main
... /* 301 main track similarities */
│       │   └── test
... /* personal test track similarities */
│       └── visualization
│           ├── main.png
│           └── test.png
├── feature_batch_extractor.py
├── __pycache__
├── pyproject.toml
├── ranker
│   ├── coarse_ranker.py
│   ├── final_mapping.json
│   ├── final_vectors.npy
│   ├── pipeline.py
│   └── precise_ranker.py
├── README.md
├── similarity.py
├── uv.lock
└── visualize_similarity.py