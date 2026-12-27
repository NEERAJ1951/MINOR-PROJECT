
import { useState } from "react";
import {
  Search, ShieldAlert, ShieldCheck, Activity,
  Ban, Filter, Clock, Globe, AlertTriangle
} from "lucide-react";
import "./LiveThreats.css";

const initialThreats = [
  { id: 1, name: "Brute Force Attack", ip: "192.168.1.105", location: "Unknown", type: "Authentication", severity: "Critical", time: "Just now", status: "Detected" },
  { id: 2, name: "Suspicious Network Traffic", ip: "10.0.0.24", location: "Unknown", type: "Network", severity: "High", time: "2 min ago", status: "Detected" },
  { id: 3, name: "Multiple Failed Logins", ip: "172.16.0.8", location: "Unknown", type: "Authentication", severity: "Medium", time: "5 min ago", status: "Detected" },
  { id: 4, name: "Port Scanning Activity", ip: "192.168.1.22", location: "Unknown", type: "Network", severity: "High", time: "8 min ago", status: "Detected" },
  { id: 5, name: "Unusual Data Transfer", ip: "10.10.0.45", location: "Unknown", type: "Data Transfer", severity: "Low", time: "12 min ago", status: "Detected" },
  { id: 6, name: "Malicious Login Attempt", ip: "172.20.0.12", location: "Unknown", type: "Authentication", severity: "Critical", time: "18 min ago", status: "Detected" },
  { id: 7, name: "Abnormal Packet Activity", ip: "192.168.2.18", location: "Unknown", type: "Network", severity: "Medium", time: "25 min ago", status: "Detected" }
];

function LiveThreats() {
  const [threats, setThreats] = useState(initialThreats);
  const [search, setSearch] = useState("");
  const [severity, setSeverity] = useState("All");

  const filtered = threats.filter((threat) => {
    const matchesSearch =
      threat.name.toLowerCase().includes(search.toLowerCase()) ||
      threat.ip.includes(search);

    const matchesSeverity =
      severity === "All" || threat.severity === severity;

    return matchesSearch && matchesSeverity;
  });

  const blockIP = (id) => {
    setThreats((previous) =>
      previous.map((threat) =>
        threat.id === id
          ? { ...threat, status: "Blocked" }
          : threat
      )
    );
  };

  const critical = threats.filter(t => t.severity === "Critical").length;
  const high = threats.filter(t => t.severity === "High").length;
  const blocked = threats.filter(t => t.status === "Blocked").length;

  return (
    <div className="threat-page">

      <div className="threat-header">
        <div>
          <p className="threat-eyebrow">SECURITY OPERATIONS / MONITORING</p>
          <h2>Live Threats<span>.</span></h2>
          <p className="threat-subtitle">
            Detect and monitor suspicious activities across your environment.
          </p>
        </div>

        <div className="monitoring-status">
          <span className="pulse-dot" />
          MONITORING ACTIVE
        </div>
      </div>

      <div className="threat-stats">
        <ThreatStat icon={Activity} label="Total Threats" value={threats.length} color="green" />
        <ThreatStat icon={ShieldAlert} label="Critical Threats" value={critical} color="red" />
        <ThreatStat icon={AlertTriangle} label="High Severity" value={high} color="orange" />
        <ThreatStat icon={ShieldCheck} label="Blocked IPs" value={blocked} color="blue" />
      </div>

      <div className="threat-panel">

        <div className="threat-panel-header">
          <div>
            <h3>Threat Detection Feed</h3>
            <p>Suspicious activities detected by the security engine</p>
          </div>

          <div className="feed-live">
            <span className="pulse-dot" /> LIVE FEED
          </div>
        </div>

        <div className="threat-controls">
          <div className="threat-search">
            <Search size={17} />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search threat name or IP address..."
            />
          </div>

          <div className="severity-select">
            <Filter size={16} />
            <select value={severity} onChange={(e) => setSeverity(e.target.value)}>
              <option value="All">All Severity</option>
              <option value="Critical">Critical</option>
              <option value="High">High</option>
              <option value="Medium">Medium</option>
              <option value="Low">Low</option>
            </select>
          </div>
        </div>

        <div className="threat-table-wrap">
          <table className="threat-table">
            <thead>
              <tr>
                <th>THREAT DETAILS</th>
                <th>SOURCE IP</th>
                <th>TYPE</th>
                <th>SEVERITY</th>
                <th>DETECTED</th>
                <th>STATUS / ACTION</th>
              </tr>
            </thead>

            <tbody>
              {filtered.map((threat) => (
                <tr key={threat.id}>
                  <td>
                    <div className="threat-name">
                      <div className="threat-alert-icon">
                        <ShieldAlert size={17} />
                      </div>
                      <strong>{threat.name}</strong>
                    </div>
                  </td>

                  <td className="ip-cell">
                    <Globe size={14} /> {threat.ip}
                  </td>

                  <td className="type-cell">{threat.type}</td>

                  <td>
                    <span className={`threat-severity ${threat.severity.toLowerCase()}`}>
                      {threat.severity}
                    </span>
                  </td>

                  <td className="time-cell">
                    <Clock size={13} /> {threat.time}
                  </td>

                  <td>
                    {threat.status === "Blocked" ? (
                      <span className="blocked-status">
                        <ShieldCheck size={14} /> Blocked
                      </span>
                    ) : (
                      <button
                        className="block-ip-btn"
                        onClick={() => blockIP(threat.id)}
                      >
                        <Ban size={13} /> Block IP
                      </button>
                    )}
                  </td>
                </tr>
              ))}

              {filtered.length === 0 && (
                <tr>
                  <td colSpan="6" className="empty-threats">
                    No matching threats found.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="threat-table-footer">
          <span>Showing {filtered.length} of {threats.length} detected events</span>
          <span><span className="pulse-dot" /> Monitoring interface active</span>
        </div>
      </div>

      <div className="threat-note">
        <ShieldCheck size={18} />
        <div>
          <strong>Security monitoring enabled</strong>
          <p>This page currently uses demonstration data. Live detection and actual IP blocking require backend integration.</p>
        </div>
      </div>

    </div>
  );
}

function ThreatStat({ icon: Icon, label, value, color }) {
  return (
    <div className="threat-stat-card">
      <div className={`threat-stat-icon ${color}`}>
        <Icon size={21} />
      </div>
      <p>{label}</p>
      <h3>{value}</h3>
      <small>Current session</small>
    </div>
  );
}

export default LiveThreats;
