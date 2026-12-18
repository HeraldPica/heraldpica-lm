# HeraldPica LM

Add punctuation and sentence boundaries to historical Chinese text. Window alignment maps predictions back to the original character sequence.

Start with the rule baseline. The small training example checks the mechanics of the pipeline. Larger task heads require compatible external checkpoints.

## Local checks

Use Python 3.11 in a virtual environment.

```sh
python -m pip install -e . pytest
python -m pytest -q tests
```

These checks exercise software behavior. They do not establish production performance.

## License

[Apache License 2.0](LICENSE) applies to the code. External resources are subject to their own terms.

[Explore HeraldPica](https://github.com/HeraldPica/heraldpica)
