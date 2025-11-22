# Smart Agriculture IoT System - Data Flow Diagram

```
                    ╔════════════════════════════════════════════════════════════════╗
                    ║                      SENSOR LAYER (IoT Devices)                ║
                    ║                                                                ║
                    ║  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐     ║
                    ║  │   Soil   │  │   Temp   │  │ Humidity │  │    pH    │     ║
                    ║  │ Moisture │  │  Sensor  │  │  Sensor  │  │  Sensor  │     ║
                    ║  └─────┬────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘     ║
                    ║        │            │             │             │            ║
                    ║  ┌─────┴────┐  ┌───┴──────┐  ┌───┴──────┐  ┌───┴──────┐     ║
                    ║  │   Light  │  │   NPK    │  │  Rain   │  │  Others  │     ║
                    ║  │  Sensor  │  │  Sensor  │  │  Gauge  │  │          │     ║
                    ║  └─────┬────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘     ║
                    ╚════════╬═════════════╬══════════════╬═════════════╬═══════════╝
                             │             │              │             │
                             └─────────────┴──────────────┴─────────────┘
                                            │
                                            │ Raw Sensor Data
                                            │ (JSON over MQTT/LoRa/WiFi)
                                            │ Every 5-60 minutes
                                            ▼
                    ╔════════════════════════════════════════════════════════════════╗
                    ║              EDGE DEVICE / GATEWAY (Raspberry Pi)              ║
                    ║                                                                ║
                    ║  ┌──────────────────────────────────────────────────────────┐ ║
                    ║  │  STEP 1: Data Collection & Validation                    │ ║
                    ║  │  • Receive sensor readings via communication protocols   │ ║
                    ║  │  • Validate data quality (range checks, null detection)  │ ║
                    ║  │  • Filter outliers and anomalies                         │ ║
                    ║  │  • Store in local SQLite database                        │ ║
                    ║  └────────────────────────────┬─────────────────────────────┘ ║
                    ║                               │                               ║
                    ║                               │ Validated Data                ║
                    ║                               ▼                               ║
                    ║  ┌──────────────────────────────────────────────────────────┐ ║
                    ║  │  STEP 2: Feature Engineering                             │ ║
                    ║  │  • Calculate daily/hourly aggregates (mean, std, min)   │ ║
                    ║  │  • Compute rolling statistics (7-day averages)           │ ║
                    ║  │  • Extract temporal features (day, month, season)        │ ║
                    ║  │  • Create derived features (water deficit, GDD)          │ ║
                    ║  └────────────────────────────┬─────────────────────────────┘ ║
                    ║                               │                               ║
                    ║                               │ Engineered Features (30+)     ║
                    ║                               ▼                               ║
                    ║  ┌──────────────────────────────────────────────────────────┐ ║
                    ║  │  STEP 3: AI Model Inference                              │ ║
                    ║  │  • Load TFLite/Pickle model (Random Forest)              │ ║
                    ║  │  • Normalize features using saved scaler                 │ ║
                    ║  │  • Run inference (<100ms latency)                        │ ║
                    ║  │  • Generate crop yield prediction (kg/hectare)           │ ║
                    ║  └────────────────────────────┬─────────────────────────────┘ ║
                    ║                               │                               ║
                    ║                               │ Predictions & Confidence      ║
                    ║                               ▼                               ║
                    ║  ┌──────────────────────────────────────────────────────────┐ ║
                    ║  │  STEP 4: Decision Engine & Recommendations               │ ║
                    ║  │  • Analyze predictions vs historical data                │ ║
                    ║  │  • Generate irrigation recommendations                   │ ║
                    ║  │  • Calculate fertilizer requirements                     │ ║
                    ║  │  • Trigger alerts for anomalies                          │ ║
                    ║  │  • Schedule optimal harvest timing                       │ ║
                    ║  └────────────────────────────┬─────────────────────────────┘ ║
                    ╚════════════════════════════════╬═══════════════════════════════╝
                                                     │
                          ┌──────────────────────────┼──────────────────────────┐
                          │                          │                          │
                          │ Recommendations          │ Analytics                │ Alerts
                          │ & Insights               │ Data                     │ & Notifications
                          ▼                          ▼                          ▼
                    ╔═══════════════╗      ╔═══════════════════╗      ╔═══════════════╗
                    ║   MOBILE APP  ║      ║   WEB DASHBOARD   ║      ║  SMS / EMAIL  ║
                    ╠═══════════════╣      ╠═══════════════════╣      ╠═══════════════╣
                    ║ • Real-time   ║      ║ • Data Analytics  ║      ║ • Critical    ║
                    ║   monitoring  ║      ║ • Visualizations  ║      ║   alerts      ║
                    ║ • Push alerts ║      ║ • Historical      ║      ║ • Daily       ║
                    ║ • Field maps  ║      ║   trends          ║      ║   reports     ║
                    ║ • Manual      ║      ║ • Multi-field     ║      ║ • Action      ║
                    ║   controls    ║      ║   comparison      ║      ║   reminders   ║
                    ║               ║      ║ • Export data     ║      ║               ║
                    ╚═══════════════╝      ╚═══════════════════╝      ╚═══════════════╝
                          │                          │                          │
                          └──────────────────────────┴──────────────────────────┘
                                                     │
                                                     │ User Actions & Feedback
                                                     │
                                                     ▼
                                            ┌─────────────────┐
                                            │  FARMER / USER  │
                                            │  Decision Maker │
                                            └─────────────────┘
```

## Data Flow Description

### Phase 1: Data Collection (Sensor Layer)
**Frequency**: Every 5-60 minutes (configurable)
- Sensors measure environmental parameters
- Data transmitted via LoRa/WiFi/4G to gateway
- Protocol: MQTT or HTTP
- Format: JSON with timestamp and sensor ID

**Example Data Packet**:
```json
{
  "sensor_id": "SOIL_01",
  "timestamp": "2024-01-15T14:30:00Z",
  "soil_moisture": 35.2,
  "soil_temp": 24.5,
  "ph": 6.7,
  "battery": 87
}
```

### Phase 2: Edge Processing (Gateway Device)
**Location**: Raspberry Pi at field edge
**Processing Time**: < 1 second

1. **Data Validation**
   - Range checking (e.g., temp between -20°C and 60°C)
   - Null value detection and interpolation
   - Outlier filtering using IQR method
   - Data quality scoring

2. **Feature Engineering**
   - Calculate daily aggregates (mean, std, min, max)
   - Compute 7-day rolling averages
   - Extract temporal features (day of year, season)
   - Create domain-specific features (e.g., water deficit = optimal - actual)

3. **AI Inference**
   - Input: 30+ engineered features
   - Model: Random Forest Regressor (TFLite optimized)
   - Output: Crop yield prediction (kg/hectare) + confidence interval
   - Latency: 50-100ms per prediction

4. **Decision Engine**
   - **Irrigation**: If soil_moisture < 25% → "Irrigate 10mm"
   - **Fertilization**: If NPK levels low → "Apply fertilizer"
   - **Alerts**: If temperature > 38°C → "Heat stress warning"
   - **Harvest**: If predicted_yield plateaus → "Optimal harvest window"

### Phase 3: User Interface (Application Layer)

**Mobile App** (React Native / Flutter)
- Real-time field monitoring
- Push notifications for critical alerts
- Interactive field maps with sensor locations
- Manual irrigation/fertilization controls

**Web Dashboard** (HTML/CSS/JavaScript)
- Historical data visualization (charts, graphs)
- Multi-field comparison analytics
- Export data to CSV/Excel
- Admin panel for system configuration

**Notifications** (SMS/Email)
- Critical alerts (e.g., sensor malfunction, extreme weather)
- Daily summary reports
- Weekly performance analytics
- Action reminders (e.g., fertilization schedule)

## Key System Characteristics

| Characteristic | Value |
|----------------|-------|
| **Data Latency** | 5-60 minutes (sensor to dashboard) |
| **Processing Time** | < 1 second (edge inference) |
| **Prediction Accuracy** | R² > 0.85 (target) |
| **Data Volume** | ~1 MB/day per field |
| **Power Consumption** | 5-10W (edge device) |
| **Scalability** | 1-1000+ hectares |
| **Reliability** | 99%+ uptime (offline capable) |

## Communication Protocols

### Sensor → Gateway
- **LoRaWAN**: 1-10 km range, low power, 0.3-50 kbps
- **WiFi**: 50-100m range, higher bandwidth, 1-300 Mbps
- **Zigbee**: 10-100m range, mesh network, 250 kbps

### Gateway → Cloud (Optional)
- **MQTT**: Lightweight publish-subscribe messaging
- **HTTP/HTTPS**: RESTful APIs for data sync
- **WebSocket**: Real-time bidirectional communication

## Data Storage Strategy

### Edge Device (Local)
- **Database**: SQLite
- **Retention**: 30-90 days of raw data
- **Size**: ~100-500 MB
- **Backup**: Daily to cloud/SD card

### Cloud (Optional)
- **Database**: PostgreSQL / MongoDB
- **Retention**: Unlimited historical data
- **Size**: Scalable
- **Purpose**: Long-term analytics, multi-site aggregation

---

This data flow ensures:
✓ **Low latency**: Edge processing eliminates cloud round-trip
✓ **Reliability**: Offline operation capability
✓ **Privacy**: Data processed locally
✓ **Scalability**: Each field operates independently
✓ **Actionability**: Automated recommendations for farmers
