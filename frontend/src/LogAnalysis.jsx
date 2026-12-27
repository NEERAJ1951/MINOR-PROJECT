
import { useState } from "react";
import Papa from "papaparse";
import {
  Upload, FileText, Search, ShieldCheck,
  ShieldAlert, Download, Activity, BrainCircuit
} from "lucide-react";
import "./LogAnalysis.css";

const MAX_TEST_RECORDS = 10;

const FEATURES = [
  "Destination Port",
  "Flow Duration",
  "Total Fwd Packets",
  "Total Length of Fwd Packets",
  "Fwd Packet Length Max",
  "Fwd Packet Length Min",
  "Fwd Packet Length Mean",
  "Fwd Packet Length Std",
  "Bwd Packet Length Max",
  "Bwd Packet Length Min",
  "Bwd Packet Length Mean",
  "Bwd Packet Length Std",
  "Flow Bytes/s",
  "Flow Packets/s",
  "Flow IAT Mean",
  "Flow IAT Std",
  "Flow IAT Max",
  "Flow IAT Min",
  "Fwd IAT Total",
  "Fwd IAT Mean",
  "Fwd IAT Std",
  "Fwd IAT Max",
  "Fwd IAT Min",
  "Bwd IAT Total",
  "Bwd IAT Mean",
  "Bwd IAT Std",
  "Bwd IAT Max",
  "Bwd IAT Min",
  "Fwd Header Length",
  "Bwd Header Length",
  "Fwd Packets/s",
  "Bwd Packets/s",
  "Min Packet Length",
  "Max Packet Length",
  "Packet Length Mean",
  "Packet Length Std",
  "Packet Length Variance",
  "FIN Flag Count",
  "PSH Flag Count",
  "ACK Flag Count",
  "Average Packet Size",
  "Subflow Fwd Bytes",
  "Init_Win_bytes_forward",
  "Init_Win_bytes_backward",
  "act_data_pkt_fwd",
  "min_seg_size_forward",
  "Active Mean",
  "Active Max",
  "Active Min",
  "Idle Mean",
  "Idle Max",
  "Idle Min"
];

function LogAnalysis() {
  const [logs, setLogs] = useState([]);
  const [records, setRecords] = useState([]);
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("All");
  const [fileName, setFileName] = useState("");
  const [uploadMessage, setUploadMessage] = useState("");
  const [processing, setProcessing] = useState(false);
  const [progress, setProgress] = useState(0);

  const malicious = logs.filter(log => log.status === "Malicious").length;
  const normal = logs.filter(log => log.status === "Normal").length;

  const filteredLogs = logs.filter(log => {
    const matchesSearch =
      log.source.toLowerCase().includes(search.toLowerCase()) ||
      log.event.toLowerCase().includes(search.toLowerCase());

    const matchesFilter =
      filter === "All" || log.status === filter;

    return matchesSearch && matchesFilter;
  });

  const handleUpload = (event) => {
    const file = event.target.files[0];
    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".csv")) {
      setUploadMessage("Please upload a CSV file containing the 52 model features.");
      return;
    }

    setFileName(file.name);
    setUploadMessage("Reading and validating CSV...");
    setRecords([]);
    setLogs([]);
    setProgress(0);

    Papa.parse(file, {
      header: true,
      skipEmptyLines: true,
      transformHeader: header => header.replace(/^\uFEFF/, "").trim(),

      complete: (result) => {
        const headers = result.meta.fields || [];
        const missingFeatures = FEATURES.filter(
          feature => !headers.includes(feature)
        );

        if (missingFeatures.length > 0) {
          setUploadMessage(
            `Invalid CSV. Missing ${missingFeatures.length} model features: ${missingFeatures.slice(0, 5).join(", ")}${missingFeatures.length > 5 ? "..." : ""}`
          );
          return;
        }

        if (!result.data.length) {
          setUploadMessage("The CSV file contains no data records.");
          return;
        }

        const sourceColumn = headers.find(header =>
          ["Source IP", "source_ip", "src_ip"].includes(header)
        );

        const timeColumn = headers.find(header =>
          ["Timestamp", "timestamp", "Time", "Date"].includes(header)
        );

        const parsedRecords = result.data.map((row, index) => ({
          id: index + 1,
          raw: row,
          source: sourceColumn ? row[sourceColumn] || "Unknown" : "Unknown",
          timestamp: timeColumn ? row[timeColumn] || "Not provided" : "Not provided"
        }));

        setRecords(parsedRecords);

        setLogs(parsedRecords.map(record => ({
          id: record.id,
          timestamp: record.timestamp,
          source: record.source,
          event: "Network flow record",
          status: "Pending",
          severity: "Low",
          confidence: null,
          riskScore: null,
          category: null,
          recommendedAction: null
        })));

        setUploadMessage(
          `${parsedRecords.length} records loaded. All 52 model features verified. Click Run ML Analysis to begin.`
        );
      },

      error: () => {
        setUploadMessage("Unable to read the CSV file.");
      }
    });

    event.target.value = "";
  };

  const runMLAnalysis = async () => {
    if (!records.length || processing) return;

    const batch = records.slice(0, MAX_TEST_RECORDS);

    setProcessing(true);
    setProgress(0);
    setUploadMessage(`Starting ML analysis of ${batch.length} records...`);

    for (let i = 0; i < batch.length; i++) {
      const record = batch[i];

      try {
        const logRecord = {};

        for (const feature of FEATURES) {
          const value = record.raw[feature]?.trim();

          logRecord[feature] =
            value === "" || value === undefined
              ? null
              : Number(value);
        }

        const payload = {
          log_record: logRecord
        };

        if (record.source !== "Unknown") {
          payload.source_ip = record.source;
        }

        const response = await fetch("/api/ml/predict", {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify(payload)
        });

        const result = await response.json();

        if (!response.ok) {
          throw new Error(
            result.detail
              ? JSON.stringify(result.detail)
              : `HTTP ${response.status}`
          );
        }

        const assessment = result.risk_assessment;

        setLogs(previous => previous.map(log =>
          log.id === record.id
            ? {
                ...log,
                status: assessment.prediction === "Normal"
                  ? "Normal"
                  : "Malicious",
                severity: assessment.risk_level,
                confidence: assessment.confidence,
                riskScore: assessment.risk_score,
                category: assessment.attack_category,
                recommendedAction: result.recommended_action
              }
            : log
        ));
      } catch (error) {
        setLogs(previous => previous.map(log =>
          log.id === record.id
            ? {
                ...log,
                status: "Error",
                event: error.message
              }
            : log
        ));
      }

      setProgress(i + 1);
      setUploadMessage(
        `ML analysis progress: ${i + 1} / ${batch.length} records`
      );
    }

    setProcessing(false);
    setUploadMessage(
      `Analysis finished. ${batch.length} records processed. Check the classification results below.`
    );
  };

  const downloadReport = () => {
    const csv = [
      "Timestamp,Source,Event,Classification,Category,Confidence,Risk Score,Severity",
      ...logs.map(log =>
        [
          log.timestamp,
          log.source,
          log.event,
          log.status,
          log.category || "",
          log.confidence ?? "",
          log.riskScore ?? "",
          log.severity
        ]
          .map(value => `"${String(value).replace(/"/g, '""')}"`)
          .join(",")
      )
    ].join("\n");

    const blob = new Blob([csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = "cybershield-ml-report.csv";
    link.click();

    URL.revokeObjectURL(url);
  };

  return (
    <div className="log-page">

      <div className="log-heading">
        <div>
          <p className="log-eyebrow">SECURITY OPERATIONS / DATA ANALYSIS</p>
          <h2>Log Analysis<span>.</span></h2>
          <p className="log-subtitle">
            Upload, inspect and analyze network activity using machine learning.
          </p>
        </div>

        <button className="log-download" onClick={downloadReport}>
          <Download size={16}/> Export Report
        </button>
      </div>

      <div className="log-stats">
        <LogStat icon={FileText} label="Total Records" value={logs.length} />
        <LogStat icon={ShieldCheck} label="Normal Activity" value={normal} />
        <LogStat icon={ShieldAlert} label="Malicious Activity" value={malicious} />
        <LogStat
          icon={Activity}
          label="Pending Analysis"
          value={logs.filter(log => log.status === "Pending").length}
        />
      </div>

      <div className="upload-panel">
        <div className="upload-icon"><Upload size={25}/></div>
        <h3>Upload Network Flow CSV</h3>
        <p>Upload a CSV containing all 52 trained model features.</p>

        <label className="upload-button">
          <Upload size={16}/> Choose CSV File
          <input
            type="file"
            accept=".csv"
            onChange={handleUpload}
            hidden
          />
        </label>

        <small>Supported format: CSV with 52 model features</small>

        {fileName && <p className="upload-filename">{fileName}</p>}
        {uploadMessage && <p className="upload-message">{uploadMessage}</p>}
      </div>

      <div className="log-table-panel">
        <div className="log-table-heading">
          <div>
            <h3>ML Prediction Results</h3>
            <p>Predictions returned by the FastAPI Random Forest model.</p>
          </div>
        </div>

        <div className="log-controls">
          <div className="log-search">
            <Search size={16}/>
            <input
              placeholder="Search IP or event..."
              value={search}
              onChange={e => setSearch(e.target.value)}
            />
          </div>

          <select value={filter} onChange={e => setFilter(e.target.value)}>
            <option value="All">All Activity</option>
            <option value="Normal">Normal</option>
            <option value="Malicious">Malicious</option>
            <option value="Pending">Pending</option>
            <option value="Error">Error</option>
          </select>
        </div>

        <div className="log-table-wrap">
          <table className="log-table">
            <thead>
              <tr>
                <th>TIMESTAMP</th>
                <th>SOURCE IP</th>
                <th>CLASSIFICATION</th>
                <th>ATTACK CATEGORY</th>
                <th>CONFIDENCE</th>
                <th>RISK SCORE</th>
                <th>SEVERITY</th>
                <th>RECOMMENDED ACTION</th>
              </tr>
            </thead>

            <tbody>
              {filteredLogs.map(log => (
                <tr key={log.id}>
                  <td>{log.timestamp}</td>
                  <td>{log.source}</td>
                  <td>
                    <span className={`log-status ${log.status.toLowerCase()}`}>
                      {log.status}
                    </span>
                  </td>
                  <td>{log.category || (log.status === "Error" ? log.event : "—")}</td>
                  <td>
                    {log.confidence !== null
                      ? `${(log.confidence * 100).toFixed(2)}%`
                      : "—"}
                  </td>
                  <td>{log.riskScore ?? "—"}</td>
                  <td>
                    <span className={`log-severity ${log.severity.toLowerCase()}`}>
                      {log.severity}
                    </span>
                  </td>
                  <td>
                   {log.recommendedAction || "—"}
                </td>
                </tr>
              ))}

              {filteredLogs.length === 0 && (
                <tr>
                  <td colSpan="8" className="log-empty">
                    No records found.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="log-footer">
          Showing {filteredLogs.length} of {logs.length} records
        </div>
      </div>

      {records.length > 0 && (
        <div className="log-notice">
          <BrainCircuit size={19}/>
          <div>
            <strong>Random Forest ML Analysis</strong>
            <p>
              First test is limited to {MAX_TEST_RECORDS} records.
              {processing
                ? ` Progress: ${progress}/${Math.min(records.length, MAX_TEST_RECORDS)}`
                : " Click below to run actual backend predictions."}
            </p>

            <button
              className="upload-button"
              onClick={runMLAnalysis}
              disabled={processing}
              style={{ marginTop: "12px", opacity: processing ? 0.6 : 1 }}
            >
              <BrainCircuit size={16}/>
              {processing ? "Analyzing..." : "Run ML Analysis"}
            </button>
          </div>
        </div>
      )}

    </div>
  );
}

function LogStat({ icon: Icon, label, value }) {
  return (
    <div className="log-stat">
      <div><Icon size={20}/></div>
      <p>{label}</p>
      <h3>{value}</h3>
    </div>
  );
}

export default LogAnalysis;
