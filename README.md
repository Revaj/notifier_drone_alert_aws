# Monitor de drones para búsqueda y rescate

S3 (`raw/`) → SQS (+ DLQ) → Lambda de contenedor (Rekognition u ONNX/YOLO, con o sin mosaicos) → DynamoDB + S3 (`annotated/`) + SNS (correo) + métricas en CloudWatch.

| Archivo | Qué hace |
|---|---|
| `app.py` | La Lambda: lee la foto y su GPS (EXIF), detecta personas, guarda el registro, dibuja los recuadros, manda la alerta y publica métricas |
| `Dockerfile`, `requirements.txt` | La imagen del contenedor |
| `template.yaml` | CloudFormation: bucket, SQS + DLQ, DynamoDB, SNS, la Lambda con LabRole y su trigger |
| `deploy.sh` | Construye la imagen, la sube a ECR y crea o actualiza el stack |
| `check_model.py` | Prueba el modelo ONNX en tu Mac con tus fotos, con el mismo código de la Lambda |
| `model/` | Aquí va `person.onnx`. Puede estar vacía mientras usas Rekognition |

## Al empezar

1. Copia las credenciales a  ~/.aws/credentials`
2. Solo la primera vez: `aws configure set region <tu_region>`.
3. Revisa con `aws sts get-caller-identity`
4. Abre Docker Desktop.

## Primer despliegue, con Rekognition

```bash
cd drone-sar
EMAIL=tu@correo.com bash deploy.sh
```

Tarda unos minutos. Luego te llega un correo *AWS Notification - Subscription Confirmation*: dale **Confirm subscription** o no recibirás las alertas.

## Probar con una foto

La carpeta que va después de `raw/` es el nombre de la misión.

```bash
BUCKET=drone-sar-$(aws sts get-caller-identity --query Account --output text)
aws s3 cp DJI_0001.JPG s3://${BUCKET}/raw/mision-01/
aws logs tail /aws/lambda/drone-processor --follow
```

Resultados:

```bash
aws dynamodb query --table-name drone-detections \
  --key-condition-expression "mission = :m" \
  --expression-attribute-values '{":m":{"S":"mision-01"}}' \
  --query 'Items[].{foto:sk.S,personas:persons.N,latencia_ms:latency_ms.N,deteccion_ms:detection_ms.N}' \
  --output table
aws s3 ls s3://${BUCKET}/annotated/ --recursive
```

Cada registro guarda el detector, los mosaicos, las cajas, la confianza, el GPS, la hora de subida, la latencia de punta a punta (de la subida al aviso) y el tiempo de detección.

## Pasar a ONNX (YOLO11n)

1. Copia el modelo que exportaste:
   ```bash
   cp ~/yolo11n.onnx model/person.onnx
   ```
2. Opcional pero recomendado: probar el modelo antes
   ```bash
   pip install boto3 onnxruntime
   python check_model.py model/person.onnx DJI_0001.JPG --tiles 3
   ```
   Te genera `DJI_0001_check_t3.jpg` con los recuadros dibujados.
3. Despliega con ONNX:
   ```bash
   bash deploy.sh Detector=onnx
   ```
   Aquí sí hay que reconstruir la imagen (sin `SKIP_BUILD`), porque el modelo va dentro.

## Experimentos A/B

Cambia de modo sin reconstruir la imagen y sube el mismo lote de fotos a una misión distinta para cada configuración. Con `Alerts=off` no te llegan 50 correos.

```bash
SKIP_BUILD=1 bash deploy.sh Detector=rekognition Tiles=1 Alerts=off
aws s3 cp ./lote/ s3://${BUCKET}/raw/exp-rek-t1/ --recursive

SKIP_BUILD=1 bash deploy.sh Detector=rekognition Tiles=3
aws s3 cp ./lote/ s3://${BUCKET}/raw/exp-rek-t3/ --recursive

SKIP_BUILD=1 bash deploy.sh Detector=onnx Tiles=1
aws s3 cp ./lote/ s3://${BUCKET}/raw/exp-onnx-t1/ --recursive

SKIP_BUILD=1 bash deploy.sh Detector=onnx Tiles=3
aws s3 cp ./lote/ s3://${BUCKET}/raw/exp-onnx-t3/ --recursive

SKIP_BUILD=1 bash deploy.sh Alerts=on        # al terminar
```

Antes de cambiar de modo, espera a que la cola se vacíe. Si no, las fotos pendientes se procesan con la configuración nueva. Para revisarla:

```bash
QUEUE_URL=$(aws sqs get-queue-url --queue-name drone-photos --query QueueUrl --output text)
aws sqs get-queue-attributes --queue-url "${QUEUE_URL}" \
  --attribute-names ApproximateNumberOfMessages ApproximateNumberOfMessagesNotVisible
```

Las métricas p50/p95 están en CloudWatch → Metrics → All metrics → **DroneSAR** → Detector, Tiles. Ahí tienes `LatencyMs`, `DetectionMs` y `Persons`; elige la estadística p50 o p95.

Otros parámetros que puedes cambiar igual: `MinConfidence=30` (para personas pequeñas conviene bajarlo), `MaxConcurrency=10` y `PersonClasses=0,1` (para un modelo entrenado con VisDrone).

## Si algo falla

- **Logs:** `aws logs tail /aws/lambda/drone-processor --since 30m`
- **Fotos que fallaron:** terminan en la DLQ.
  ```bash
  DLQ_URL=$(aws sqs get-queue-url --queue-name drone-photos-dlq --query QueueUrl --output text)
  aws sqs get-queue-attributes --queue-url "${DLQ_URL}" --attribute-names ApproximateNumberOfMessages
  ```
- **El stack falla al crearse:** CloudFormation → drone-sar → Events muestra qué recurso falló y por qué.

## Al terminar borrar todo

```bash
aws s3 rm s3://${BUCKET} --recursive
aws cloudformation delete-stack --stack-name drone-sar
aws ecr delete-repository --repository-name drone-sar --force
aws ecr delete-repository --repository-name smoke-test --force
aws lambda delete-function --function-name smoke-test
```
## Modelo entrenado
https://huggingface.co/Pigrux/yolo_heridal/blob/main/README.md
