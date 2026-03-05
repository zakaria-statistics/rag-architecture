# TechNova Product Documentation

## NovaSuite Platform Overview

NovaSuite is TechNova's flagship enterprise platform for workflow automation. It consists of three core components:

- **NovaFlow**: Visual workflow builder with drag-and-drop interface
- **NovaData**: Real-time data pipeline management
- **NovaInsight**: Analytics dashboard with AI-powered recommendations

## NovaFlow API Reference

### Authentication

All API requests require a bearer token obtained via OAuth 2.0:

```
POST /api/v2/auth/token
Content-Type: application/json
{
  "client_id": "your_client_id",
  "client_secret": "your_client_secret",
  "grant_type": "client_credentials"
}
```

Tokens expire after 1 hour. Use refresh tokens for long-running integrations.

### Workflow Endpoints

- `GET /api/v2/workflows` - List all workflows
- `POST /api/v2/workflows` - Create a new workflow
- `GET /api/v2/workflows/{id}` - Get workflow details
- `PUT /api/v2/workflows/{id}` - Update a workflow
- `DELETE /api/v2/workflows/{id}` - Delete a workflow
- `POST /api/v2/workflows/{id}/execute` - Trigger workflow execution

### Rate Limits

- Free tier: 100 requests/hour
- Pro tier: 10,000 requests/hour
- Enterprise tier: Unlimited (fair use policy applies)

## NovaData Pipeline Configuration

Pipelines are defined using YAML configuration:

```yaml
pipeline:
  name: customer-etl
  source:
    type: postgresql
    connection: ${DB_CONNECTION_STRING}
  transforms:
    - type: filter
      condition: "status = 'active'"
    - type: aggregate
      group_by: region
      metrics: [count, avg_revenue]
  sink:
    type: data-warehouse
    table: customer_summary
  schedule: "0 */6 * * *"
```

## NovaInsight Dashboard

NovaInsight provides real-time analytics with the following features:
- Custom metric definitions with SQL or natural language
- Anomaly detection using statistical models
- Automated report generation and email distribution
- Role-based access control for sensitive data views
- Export to PDF, CSV, or direct API access
