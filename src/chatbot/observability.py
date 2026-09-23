"""Shared Powertools instances so every module logs/traces/emits metrics consistently."""

from aws_lambda_powertools import Logger, Metrics, Tracer

logger = Logger(service="bicivento-chatbot")
tracer = Tracer(service="bicivento-chatbot")
metrics = Metrics(namespace="Bicivento/Chatbot", service="bicivento-chatbot")
