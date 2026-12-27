
import { useState } from "react";
import {
  FileText, Download, ShieldAlert, ShieldCheck,
  Activity, CalendarDays, FileSpreadsheet
} from "lucide-react";
import "./Reports.css";

function Reports() {
  const [reports] = useState([
    {
      id: "RPT-001",
      name: "Weekly Security Overview",
      date: "27 Dec 2026",
      threats: 1284,
      risk: "Low",
      status: "Completed"
    },
    {
      id: "RPT-002",
      name: "Threat Detection Report",
      date: "26 Dec 2026",
      threats: 856,
      risk: "Medium",
      status: "Completed"
    },
    {
      id: "RPT-003",
      name: "Network Activity Report",
      date: "24 Dec 2026",
      threats: 492,
      risk: "Low",
      status: "Completed"
    }
  ]);

  return (
    <div className="content reports-page">
      <section className="welcome">
        <div>
          <p className="eyebrow">SECURITY DOCUMENTATION</p>
          <h2>Security Reports<span>.</span></h2>
          <p className="muted">
            Review and manage your security activity reports.
          </p>
        </div>

        <div className="live-badge">
          <FileText size={15} />
          REPORT CENTER
        </div>
      </section>

      <section className="stats-grid">
        <div className="panel stat-card">
          <div className="stat-icon"><FileText /></div>
          <p>Total Reports</p>
          <h2>03</h2>
          <small>Available demo reports</small>
        </div>

        <div className="panel stat-card">
          <div className="stat-icon"><ShieldAlert /></div>
          <p>Threats Detected</p>
          <h2>2,632</h2>
          <small>Across sample reports</small>
        </div>

        <div className="panel stat-card">
          <div className="stat-icon"><ShieldCheck /></div>
          <p>Completed Reports</p>
          <h2>03</h2>
          <small>Ready for review</small>
        </div>

        <div className="panel stat-card">
          <div className="stat-icon"><Activity /></div>
          <p>Report Status</p>
          <h2>Active</h2>
          <small>Demo report center</small>
        </div>
      </section>

      <section className="panel reports-table-panel">
        <div className="panel-heading">
          <div>
            <h3>Generated Reports</h3>
            <p>Available security reports</p>
          </div>
          <span className="period">3 REPORTS</span>
        </div>

        <div className="reports-list">
          {reports.map((report) => (
            <div className="report-row" key={report.id}>
              <div className="report-icon">
                <FileSpreadsheet size={20} />
              </div>

              <div className="report-info">
                <strong>{report.name}</strong>
                <small>{report.id} · {report.date}</small>
              </div>

              <div className="report-threats">
                <strong>{report.threats.toLocaleString()}</strong>
                <small>Threats</small>
              </div>

              <span className={`report-risk ${report.risk.toLowerCase()}`}>
                {report.risk} Risk
              </span>

              <span className="report-status">
                <span className="status-dot" />
                {report.status}
              </span>

              <button
                className="report-download"
                onClick={() => {
                  const content = [
                    "CYBERSHIELD AI - SECURITY REPORT",
                    `Report: ${report.name}`,
                    `Report ID: ${report.id}`,
                    `Date: ${report.date}`,
                    `Threats detected: ${report.threats}`,
                    `Risk level: ${report.risk}`,
                    `Status: ${report.status}`,
                    "",
                    "Note: This is a sample report generated using demo data."
                  ].join("\n");

                  const blob = new Blob([content], {
                    type: "text/plain"
                  });

                  const url = URL.createObjectURL(blob);
                  const link = document.createElement("a");
                  link.href = url;
                  link.download = `${report.id}.txt`;
                  link.click();
                  URL.revokeObjectURL(url);
                }}
                title="Download report"
              >
                <Download size={17} />
              </button>
            </div>
          ))}
        </div>
      </section>

      <div className="report-note">
        <CalendarDays size={17} />
        <span>
          These are sample reports. Live report generation will be connected
          to the CyberShield AI backend later.
        </span>
      </div>
    </div>
  );
}

export default Reports;
