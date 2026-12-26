import json

from src.pipeline.pipeline import compile_pipeline


def test_compile_pipeline_offline(tmp_path):
    output = tmp_path / "pipeline.json"
    compile_pipeline(str(output))

    assert output.exists()
    text = output.read_text()
    assert "breast-cancer-rf-pipeline" in text
    assert "deploy_model" in text

    spec = json.loads(text)
    assert "deploy_model" in spec["root"]["inputDefinitions"]["parameters"]
