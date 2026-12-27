
import { useState } from "react";
import {
  User, ShieldCheck, Bell, LockKeyhole,
  Monitor, Save, RotateCcw
} from "lucide-react";
import "./Settings.css";

function Settings() {
  const [profile, setProfile] = useState({
    name: "Administrator",
    email: "admin@cybershield.ai",
    role: "Security Analyst"
  });

  const [notifications, setNotifications] = useState({
    critical: true,
    high: true,
    medium: false,
    reports: true
  });

  const [security, setSecurity] = useState({
    loginAlerts: true,
    sessionTimeout: true,
    twoFactor: false
  });

  const updateProfile = (field, value) => {
    setProfile((previous) => ({
      ...previous,
      [field]: value
    }));
  };

  const toggleNotification = (field) => {
    setNotifications((previous) => ({
      ...previous,
      [field]: !previous[field]
    }));
  };

  const toggleSecurity = (field) => {
    setSecurity((previous) => ({
      ...previous,
      [field]: !previous[field]
    }));
  };

  return (
    <div className="content settings-page">

      <section className="welcome">
        <div>
          <p className="eyebrow">SYSTEM CONFIGURATION</p>
          <h2>Settings<span>.</span></h2>
          <p className="muted">
            Manage your profile and security preferences.
          </p>
        </div>
      </section>

      {/* PROFILE */}
      <section className="panel settings-panel">
        <div className="settings-heading">
          <div className="settings-icon"><User /></div>
          <div>
            <h3>Profile Settings</h3>
            <p>Manage your administrator information.</p>
          </div>
        </div>

        <div className="settings-fields">
          <label>
            Full Name
            <input
              value={profile.name}
              onChange={(e) => updateProfile("name", e.target.value)}
            />
          </label>

          <label>
            Email Address
            <input
              type="email"
              value={profile.email}
              onChange={(e) => updateProfile("email", e.target.value)}
            />
          </label>

          <label>
            Role
            <input
              value={profile.role}
              onChange={(e) => updateProfile("role", e.target.value)}
            />
          </label>
        </div>
      </section>

      {/* NOTIFICATIONS */}
      <section className="panel settings-panel">
        <div className="settings-heading">
          <div className="settings-icon"><Bell /></div>
          <div>
            <h3>Notification Preferences</h3>
            <p>Choose which security events you want to receive.</p>
          </div>
        </div>

        <div className="settings-options">
          {[
            ["critical", "Critical Threat Alerts", "Immediate alerts for critical threats."],
            ["high", "High Risk Alerts", "Notifications for high-risk activities."],
            ["medium", "Medium Risk Alerts", "Updates for medium-risk activities."],
            ["reports", "Report Notifications", "Updates when reports are generated."]
          ].map(([key, title, description]) => (
            <div className="setting-row" key={key}>
              <div>
                <strong>{title}</strong>
                <small>{description}</small>
              </div>

              <button
                className={`toggle-switch ${notifications[key] ? "enabled" : ""}`}
                onClick={() => toggleNotification(key)}
                aria-label={`Toggle ${title}`}
                aria-pressed={notifications[key]}
              >
                <span />
              </button>
            </div>
          ))}
        </div>
      </section>

      {/* SECURITY */}
      <section className="panel settings-panel">
        <div className="settings-heading">
          <div className="settings-icon"><ShieldCheck /></div>
          <div>
            <h3>Security Preferences</h3>
            <p>Configure account security options.</p>
          </div>
        </div>

        <div className="settings-options">
          {[
            ["loginAlerts", "Login Alerts", "Receive alerts for new login activity."],
            ["sessionTimeout", "Session Timeout", "Enable automatic session timeout."],
            ["twoFactor", "Two-Factor Authentication", "Enable an additional login verification step."]
          ].map(([key, title, description]) => (
            <div className="setting-row" key={key}>
              <div>
                <strong>{title}</strong>
                <small>{description}</small>
              </div>

              <button
                className={`toggle-switch ${security[key] ? "enabled" : ""}`}
                onClick={() => toggleSecurity(key)}
                aria-label={`Toggle ${title}`}
                aria-pressed={security[key]}
              >
                <span />
              </button>
            </div>
          ))}
        </div>
      </section>

      {/* SYSTEM */}
      <section className="panel settings-panel">
        <div className="settings-heading">
          <div className="settings-icon"><Monitor /></div>
          <div>
            <h3>System Information</h3>
            <p>Current application configuration.</p>
          </div>
        </div>

        <div className="system-info-grid">
          <div>
            <small>Application</small>
            <strong>CyberShield AI</strong>
          </div>
          <div>
            <small>Version</small>
            <strong>1.0.0</strong>
          </div>
          <div>
            <small>Environment</small>
            <strong>Development</strong>
          </div>
          <div>
            <small>Backend Status</small>
            <strong className="demo-status">Not Connected</strong>
          </div>
        </div>
      </section>

      <div className="settings-actions">
        <button
          className="settings-reset"
          onClick={() => {
            setNotifications({
              critical: true,
              high: true,
              medium: false,
              reports: true
            });
            setSecurity({
              loginAlerts: true,
              sessionTimeout: true,
              twoFactor: false
            });
          }}
        >
          <RotateCcw size={16} />
          Reset Preferences
        </button>

        <button
          className="settings-save"
          onClick={() => window.alert("Settings updated for this session.")}
        >
          <Save size={16} />
          Save Changes
        </button>
      </div>

      <p className="settings-note">
        Settings currently apply only to this frontend session.
        Persistent storage and backend authentication will be added later.
      </p>

    </div>
  );
}

export default Settings;
