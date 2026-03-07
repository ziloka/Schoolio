# https://paddlepaddle.github.io/PaddleX/3.0/en/pipeline_usage/tutorials/ocr_pipelines/PP-StructureV3.html#22-python-script-integration
# https://github.com/PaddlePaddle/PaddleOCR/discussions/17350

from paddlex import create_pipeline

pipeline = create_pipeline(pipeline="PP-StructureV3")

output = pipeline.predict(
    input="./GES286_Syllabus_Sp26_CKaylor.pdf",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)
for res in output:
    res.print() ## Print the structured prediction output
    res.save_to_json(save_path="output/pdf.json") ## Save the structured JSON result of the current image
    # res.save_to_markdown(save_path="output") ## Save the result of the current image in Markdown format