
import { useState } from "react";
import {
  Upload, FileText, Search, ShieldCheck,
  ShieldAlert, Trash2, Download, Activity
} from "lucide-react";
import "./LogAnalysis.css";

const sampleLogs = [
  { id: 1, timestamp: "2026-12-27 10:15:22", source: "192.168.1.105", event: "Failed login attempt", status: "Malicious", severity: "Critical" },
  { id: 2, timestamp: "2026-12-27 10:16:10", source: "10.0.0.24", event: "Normal network request", status: "Normal", severity: "Low" },
  { id: 3, timestamp: "2026-12-27 10:17:45", source: "172.16.0.8", event: "Multiple login failures", status: "Malicious", severity: "High" },
  { id: 4, timestamp: "2026-12-27 10:18:12", source: "192.168.1.22", event: "Port scanning activity", status: "Malicious", severity: "High" },
  { id: 5, timestamp: "2026-12-27 10:19:30", source: "10.0.0.45", event: "Successful user login", status: "Normal", severity: "Low" },
  { id: 6, timestamp: "2026-12-27 10:20:11", source: "172.20.0.12", event: "Unusual data transfer", status: "Malicious", severity: "Medium" }
];

function LogAnalysis() {
  const [logs, setLogs] = useState(sampleLogs);
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("All");
  const [fileName, setFileName] = useState("");
  const [uploadMessage, setUploadMessage] = useState("");

  const malicious = logs.filter(log => log.status === "Malicious").length;
  const normal = logs.filter(log => log.status === "Normal").length;

  const filteredLogs = logs.filter(log => {
    const matchesSearch =
      log.source.includes(search) ||
      log.event.toLowerCase().includes(search.toLowerCase());

    const matchesFilter =
      filter === "All" || log.status === filter;

    return matchesSearch && matchesFilter;
  });

  const handleUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    const extension = file.name.split(".").pop().toLowerCase();

    if (!["csv", "txt"].includes(extension)) {
      setUploadMessage("Please upload a CSV or TXT file.");
      return;
    }

    setFileName(file.name);
    setUploadMessage("File uploaded. Reading records...");

    try {
      const text = await file.text();

      let rows = [];

      if (extension === "csv") {
        const lines = text.trim().split(/\r?\n/);
        const headers = lines[0].split(",").map(h => h.trim().toLowerCase());

        const findColumn = (names) =>
          headers.findIndex(h => names.includes(h));

        const ipIndex = findColumn(["source", "ip", "source_ip", "src_ip"]);
        const eventIndex = findColumn(["event", "message", "activity", "log"]);
        const timeIndex = findColumn(["timestamp", "time", "date"]);
        const severityIndex = findColumn(["severity", "level"]);

        rows = lines.slice(1).filter(Boolean).map((line, index) => {
          const values = line.split(",").map(v => v.trim());
          const severity = severityIndex >= 0 ? values[severityIndex] : "Low";

          return {
            id: index + 1,
            timestamp: timeIndex >= 0 ? values[timeIndex] : "Not provided",
            source: ipIndex >= 0 ? values[ipIndex] : "Unknown",
            event: eventIndex >= 0 ? values[eventIndex] : line,
            severity: ["Critical", "High", "Medium", "Low"].includes(severity)
              ? severity
              : "Low",
            status: "Pending"
          };
        });
      } else {
        rows = text.split(/\r?\n/).filter(Boolean).map((line, index) => ({
          id: index + 1,
          timestamp: "Not provided",
          source: "Unknown",
          event: line,
          severity: "Low",
          status: "Pending"
        }));
      }

      setLogs(rows);
      setUploadMessage(`${rows.length} records loaded successfully. ML prediction is not connected yet.`);
    } catch {
      setUploadMessage("Unable to read this file.");
    }
  };

  const downloadReport = () => {
    const csv = [
      "Timestamp,Source,Event,Status,Severity",
      ...logs.map(log =>
        [log.timestamp, log.source, log.event, log.status, log.severity]
          .map(value => `"${String(value).replace(/"/g, '""')}"`)
          .join(",")
      )
    ].join("\n");

    const blob = new Blob([csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "cybershield-log-report.csv";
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
            Upload, inspect and analyze system activity logs.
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
        <LogStat icon={Activity} label="Pending Analysis" value={logs.filter(l => l.status === "Pending").length} />
      </div>

      <div className="upload-panel">
        <div className="upload-icon"><Upload size={25}/></div>
        <h3>Upload System Logs</h3>
        <p>Upload your CSV or TXT log file for inspection.</p>

        <label className="upload-button">
          <Upload size={16}/> Choose Log File
          <input
            type="file"
            accept=".csv,.txt"
            onChange={handleUpload}
            hidden
          />
        </label>

        <small>Supported formats: CSV, TXT</small>

        {fileName && <p className="upload-filename">{fileName}</p>}
        {uploadMessage && <p className="upload-message">{uploadMessage}</p>}
      </div>

      <div className="log-table-panel">
        <div className="log-table-heading">
          <div>
            <h3>Log Records</h3>
            <p>Review system activity and classification status.</p>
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
          </select>
        </div>

        <div className="log-table-wrap">
          <table className="log-table">
            <thead>
              <tr>
                <th>TIMESTAMP</th>
                <th>SOURCE IP</th>
                <th>EVENT DETAILS</th>
                <th>CLASSIFICATION</th>
                <th>SEVERITY</th>
              </tr>
            </thead>

            <tbody>
              {filteredLogs.map(log => (
                <tr key={log.id}>
                  <td>{log.timestamp}</td>
                  <td>{log.source}</td>
                  <td>{log.event}</td>
                  <td>
                    <span className={`log-status ${log.status.toLowerCase()}`}>
                      {log.status}
                    </span>
                  </td>
                  <td>
                    <span className={`log-severity ${log.severity.toLowerCase()}`}>
                      {log.severity}
                    </span>
                  </td>
                </tr>
              ))}

              {filteredLogs.length === 0 && (
                <tr><td colSpan="5" className="log-empty">No records found.</td></tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="log-footer">
          Showing {filteredLogs.length} of {logs.length} records
        </div>
      </div>

      <div className="log-notice">
        <ShieldCheck size={19}/>
        <div>
          <strong>Log processing interface ready</strong>
          <p>File reading and preview are available. Actual malicious activity prediction requires backend ML integration.</p>
        </div>
      </div>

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
