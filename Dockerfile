FROM public.ecr.aws/lambda/python:3.12

COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

# The ONNX model goes in model/person.onnx (the folder may stay empty while you use Rekognition).
COPY model/ ${LAMBDA_TASK_ROOT}/model/
COPY app.py ${LAMBDA_TASK_ROOT}/

CMD ["app.handler"]
