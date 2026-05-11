from __future__ import annotations
import json
import os
import time
import asyncio
from datetime import datetime
from typing import Any, Callable, Optional
from dataclasses import dataclass, field

PATROL_DATA_FILE = "patrol_data.json"
AGENT_LOG_FILE = "agent_activity.log"


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable = None

    def to_openai_format(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.parameters,
                    "required": [k for k, v in self.parameters.items() if v.get("required", False)]
                }
            }
        }


@dataclass
class AgentTask:
    task_id: str
    task_type: str
    description: str
    status: str = "pending"
    assigned_agent: str = ""
    result: Any = None
    created_at: float = field(default_factory=time.time)
    completed_at: float = None


class BaseAgent:
    def __init__(self, name: str, description: str, icon: str = "🤖"):
        self.name = name
        self.description = description
        self.icon = icon
        self.tools: list[Tool] = []
        self.status = "idle"

    def add_tool(self, tool: Tool):
        self.tools.append(tool)

    def get_tools_openai_format(self):
        return [t.to_openai_format() for t in self.tools]

    def get_tool_by_name(self, name: str) -> Optional[Tool]:
        for t in self.tools:
            if t.name == name:
                return t
        return None

    async def execute_tool(self, tool_name: str, params: dict) -> dict:
        tool = self.get_tool_by_name(tool_name)
        if not tool:
            return {"ok": False, "error": f"工具 {tool_name} 不存在"}
        if not tool.func:
            return {"ok": False, "error": f"工具 {tool_name} 未绑定函数"}
        try:
            self.status = "working"
            result = await tool.func(**params) if asyncio.iscoroutinefunction(tool.func) else tool.func(**params)
            self.status = "idle"
            return result
        except Exception as e:
            self.status = "error"
            return {"ok": False, "error": str(e)}

    def to_dict(self):
        return {
            "name": self.name,
            "description": self.description,
            "icon": self.icon,
            "status": self.status,
            "tools": [t.name for t in self.tools]
        }


class DispatcherAgent(BaseAgent):
    def __init__(self):
        super().__init__("调度智能体", "理解用户意图，分配任务给专家智能体，协调多智能体协作", "🧠")
        self.agents: dict[str, BaseAgent] = {}

    def register_agent(self, agent: BaseAgent):
        self.agents[agent.name] = agent

    def get_agent(self, name: str) -> Optional[BaseAgent]:
        return self.agents.get(name)

    def get_all_agents_info(self):
        return {name: agent.to_dict() for name, agent in self.agents.items()}

    def analyze_intent(self, user_message: str) -> dict:
        keywords_map = {
            "识别专家": ["砂石", "识别", "种类", "图像", "分类", "石子", "骨料"],
            "预测专家": ["强度", "预测", "抗压", "混凝土强度", "指标", "水泥指标", "坍落度"],
            "配比专家": ["配比", "推荐", "优化", "成本", "配合比", "方案"],
            "巡检专家": ["巡检", "检查", "异常", "预警", "趋势", "报告", "最近", "历史"],
            "报告生成器": ["报告", "导出", "统计", "汇总", "总结"]
        }

        matched_agents = []
        matched_tools = []
        for agent_name, keywords in keywords_map.items():
            if any(kw in user_message for kw in keywords):
                matched_agents.append(agent_name)

        if not matched_agents:
            matched_agents = ["巡检专家"]

        return {
            "user_message": user_message,
            "matched_agents": matched_agents,
            "primary_agent": matched_agents[0] if matched_agents else "巡检专家"
        }

    async def dispatch(self, user_message: str, context: dict = None) -> dict:
        intent = self.analyze_intent(user_message)
        results = []
        for agent_name in intent["matched_agents"]:
            agent = self.get_agent(agent_name)
            if agent:
                results.append({
                    "agent": agent_name,
                    "icon": agent.icon,
                    "status": "dispatched"
                })

        return {
            "ok": True,
            "intent": intent,
            "dispatched_agents": results,
            "message": self._generate_dispatch_message(intent)
        }

    def _generate_dispatch_message(self, intent: dict) -> str:
        agents = intent["matched_agents"]
        if len(agents) == 1:
            return f"正在调用{agents[0]}为您处理..."
        else:
            return f"正在协调{'、'.join(agents)}为您处理..."


class PatrolAgent(BaseAgent):
    def __init__(self):
        super().__init__("巡检专家", "数据质量监控，检测异常数据，保障数据可靠性", "🔍")
        self.patrol_results: list[dict] = []
        self.alerts: list[dict] = []
        self.last_patrol_time = None
        self.patrol_config = {
            "daily_enabled": True,
            "daily_hour": 9,
            "stale_data_hours": 24,
            "pass_rate_warning": 80,
            "pass_rate_critical": 60
        }

    def add_alert(self, level: str, title: str, message: str, suggestion: str = "", source: str = ""):
        alert = {
            "id": f"alert_{int(time.time())}_{len(self.alerts)}",
            "level": level,
            "title": title,
            "message": message,
            "suggestion": suggestion,
            "source": source,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp_unix": time.time(),
            "handled": False,
            "handled_by": None,
            "handled_at": None
        }
        self.alerts.insert(0, alert)
        if len(self.alerts) > 500:
            self.alerts = self.alerts[:500]
        return alert

    def get_alerts(self, level: str = None, handled: bool = None, limit: int = 50):
        result = self.alerts
        if level:
            result = [a for a in result if a["level"] == level]
        if handled is not None:
            result = [a for a in result if a["handled"] == handled]
        return result[:limit]

    def handle_alert(self, alert_id: str, handler: str = ""):
        for alert in self.alerts:
            if alert["id"] == alert_id:
                alert["handled"] = True
                alert["handled_by"] = handler
                alert["handled_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                return alert
        return None

    def add_patrol_result(self, patrol_type: str, findings: list, summary: str):
        result = {
            "id": f"patrol_{int(time.time())}",
            "type": patrol_type,
            "findings": findings,
            "summary": summary,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp_unix": time.time()
        }
        self.patrol_results.insert(0, result)
        if len(self.patrol_results) > 200:
            self.patrol_results = self.patrol_results[:200]
        self.last_patrol_time = time.time()
        return result

    def get_patrol_results(self, limit: int = 20):
        return self.patrol_results[:limit]

    def check_data_completeness(self, records: list) -> dict:
        missing_count = 0
        total = len(records)
        if total == 0:
            return {"ok": True, "status": "normal", "message": "暂无数据记录", "missing_count": 0, "total": 0}

        for r in records:
            details = r.get("details", {})
            if not details or len(details) == 0:
                missing_count += 1

        missing_rate = (missing_count / total * 100) if total > 0 else 0

        if missing_rate > 50:
            status = "critical"
            message = f"数据完整性差：{missing_count}/{total} 条记录缺少详细信息（{missing_rate:.0f}%）"
        elif missing_rate > 20:
            status = "warning"
            message = f"部分数据缺失：{missing_count}/{total} 条记录缺少详细信息（{missing_rate:.0f}%）"
        else:
            status = "normal"
            message = f"数据完整性良好：{total - missing_count}/{total} 条记录完整"

        return {
            "ok": True,
            "status": status,
            "message": message,
            "missing_count": missing_count,
            "total": total,
            "missing_rate": round(missing_rate, 1)
        }

    def check_data_range(self, records: list) -> dict:
        abnormal_records = []
        total = len(records)

        for r in records:
            details = r.get("details", {})
            r_type = r.get("type", "")
            timestamp = r.get("timestamp", "未知时间")
            username = r.get("_username", "")

            if r_type == "concrete":
                strength = details.get("预测抗压强度(MPa)")
                if strength:
                    try:
                        val = float(strength)
                        if val < 0 or val > 100:
                            abnormal_records.append({
                                "record_id": r.get("id", ""),
                                "field": "抗压强度",
                                "value": val,
                                "reason": "超出合理范围(0-100 MPa)",
                                "timestamp": timestamp,
                                "type": "混凝土预测",
                                "username": username
                            })
                    except:
                        pass

                slump = details.get("预测坍落度(mm)")
                if slump:
                    try:
                        val = float(slump)
                        if val < 0 or val > 300:
                            abnormal_records.append({
                                "record_id": r.get("id", ""),
                                "field": "坍落度",
                                "value": val,
                                "reason": "超出合理范围(0-300 mm)",
                                "timestamp": timestamp,
                                "type": "混凝土预测",
                                "username": username
                            })
                    except:
                        pass

            elif r_type == "sand":
                for field in ["含泥量(%)", "泥块含量(%)"]:
                    val = details.get(field)
                    if val:
                        try:
                            v = float(val)
                            if v < 0 or v > 100:
                                abnormal_records.append({
                                    "record_id": r.get("id", ""),
                                    "field": field,
                                    "value": v,
                                    "reason": "百分比超出范围(0-100%)",
                                    "timestamp": timestamp,
                                    "type": "砂石检测",
                                    "username": username
                                })
                        except:
                            pass

        abnormal_count = len(abnormal_records)
        abnormal_rate = (abnormal_count / total * 100) if total > 0 else 0

        if abnormal_count >= 3:
            status = "critical"
            message = f"发现 {abnormal_count} 条异常值数据（{abnormal_rate:.0f}%），数值明显偏离正常范围"
        elif abnormal_count >= 1:
            status = "warning"
            message = f"发现 {abnormal_count} 条数据可能存在异常值，请核查"
        else:
            status = "normal"
            message = f"所有 {total} 条数据的数值范围正常"

        return {
            "ok": True,
            "status": status,
            "message": message,
            "abnormal_count": abnormal_count,
            "abnormal_records": abnormal_records[:5]
        }

    def check_data_freshness(self, records: list) -> dict:
        if not records:
            return {"ok": True, "status": "warning", "message": "暂无任何检测记录", "hours_since_last": None}

        latest_time = None
        for r in records:
            ts = r.get("timestamp", "")
            try:
                t = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
                if latest_time is None or t > latest_time:
                    latest_time = t
            except:
                pass

        if not latest_time:
            return {"ok": True, "status": "warning", "message": "无法解析记录时间戳", "hours_since_last": None}

        now = datetime.now()
        hours_since = (now - latest_time).total_seconds() / 3600
        stale_threshold = self.patrol_config.get("stale_data_hours", 24)

        if hours_since > stale_threshold * 2:
            status = "critical"
            message = f"数据严重过期！最后更新于 {latest_time.strftime('%m/%d %H:%M')}，已过 {hours_since:.0f} 小时"
        elif hours_since > stale_threshold:
            status = "warning"
            message = f"数据较旧：最后更新于 {latest_time.strftime('%m/%d %H:%M')}，已过 {hours_since:.0f} 小时"
        else:
            status = "normal"
            message = f"数据及时：最后更新于 {latest_time.strftime('%m/%d %H:%M')}（{hours_since:.1f} 小时前）"

        return {
            "ok": True,
            "status": status,
            "message": message,
            "last_update": latest_time.strftime("%Y-%m-%d %H:%M:%S"),
            "hours_since_last": round(hours_since, 1)
        }

    def check_pass_rate(self, records: list) -> dict:
        if not records:
            return {"ok": True, "status": "normal", "message": "暂无数据", "pass_count": 0, "total": 0, "pass_rate": 100}

        pass_count = 0
        fail_count = 0

        for r in records:
            details = r.get("details", {})
            result = details.get("结果", "") or r.get("result", "")
            if "不合格" in result or "异常" in result or "失败" in result:
                fail_count += 1
            else:
                pass_count += 1

        total = pass_count + fail_count
        pass_rate = (pass_count / total * 100) if total > 0 else 100

        warn_threshold = self.patrol_config.get("pass_rate_warning", 80)
        crit_threshold = self.patrol_config.get("pass_rate_critical", 60)

        if pass_rate < crit_threshold:
            status = "critical"
            message = f"合格率过低！仅 {pass_rate:.1f}%（{pass_count}/{total} 合格），远低于标准"
        elif pass_rate < warn_threshold:
            status = "warning"
            message = f"合格率偏低：{pass_rate:.1f}%（{pass_count}/{total} 合格），建议关注"
        else:
            status = "normal"
            message = f"合格率良好：{pass_rate:.1f}%（{pass_count}/{total} 合格）"

        return {
            "ok": True,
            "status": status,
            "message": message,
            "pass_count": pass_count,
            "fail_count": fail_count,
            "total": total,
            "pass_rate": round(pass_rate, 1)
        }

    def run_daily_patrol(self, users_data: dict) -> dict:
        findings = []
        alert_count = {"info": 0, "warning": 0, "critical": 0}

        all_records = []
        for username, udata in users_data.items():
            usage_records = udata.get("usage_records", [])
            for r in usage_records:
                r["_username"] = username
                all_records.append(r)

        all_records.sort(key=lambda x: x.get("timestamp", ""), reverse=True)

        concrete_records = [r for r in all_records if r.get("type") == "concrete"]
        sand_records = [r for r in all_records if r.get("type") == "sand"]

        checks = [
            ("数据完整性", self.check_data_completeness(all_records)),
            ("数据范围检查", self.check_data_range(all_records)),
            ("数据时效性", self.check_data_freshness(all_records)),
        ]

        if concrete_records:
            checks.append(("混凝土合格率", self.check_pass_rate(concrete_records)))
        if sand_records:
            checks.append(("砂石合格率", self.check_pass_rate(sand_records)))

        for check_name, result in checks:
            finding = {
                "type": check_name,
                "status": result["status"],
                "message": result["message"]
            }

            # 添加详细信息到 findings
            if check_name == "数据范围检查" and "abnormal_records" in result:
                finding["details"] = {
                    "abnormal_count": result.get("abnormal_count", 0),
                    "abnormal_list": result.get("abnormal_records", [])
                }
            elif check_name == "数据完整性" and "missing_rate" in result:
                finding["details"] = {
                    "missing_count": result.get("missing_count", 0),
                    "total": result.get("total", 0),
                    "missing_rate": result.get("missing_rate", 0)
                }
            elif check_name in ["混凝土合格率", "砂石合格率"] and "pass_rate" in result:
                finding["details"] = {
                    "pass_count": result.get("pass_count", 0),
                    "fail_count": result.get("fail_count", 0),
                    "total": result.get("total", 0),
                    "pass_rate": result.get("pass_rate", 100)
                }
            elif check_name == "数据时效性" and "hours_since_last" in result:
                finding["details"] = {
                    "last_update": result.get("last_update", ""),
                    "hours_since_last": result.get("hours_since_last", 0)
                }

            findings.append(finding)

            if result["status"] == "critical":
                alert_count["critical"] += 1

                # 生成详细的预警信息
                detail_msg = result["message"]
                if check_name == "数据范围检查" and "abnormal_records" in result:
                    abnormal_list = result.get("abnormal_records", [])
                    if abnormal_list:
                        detail_msg += "\n\n异常详情：\n"
                        for i, ab in enumerate(abnormal_list[:5], 1):
                            field = ab.get("field", "")
                            value = ab.get("value", "")
                            reason = ab.get("reason", "")
                            ts = ab.get("timestamp", "时间未知")
                            r_type = ab.get("type", "未知类型")
                            username = ab.get("username", "")

                            detail_msg += f"\n  [{i}] {r_type} - {ts}"
                            detail_msg += f"\n      字段：{field} = {value}"
                            detail_msg += f"\n      原因：{reason}"
                            if username:
                                detail_msg += f"\n      用户：{username}"

                self.add_alert(
                    level="critical",
                    title=f"{check_name} - 严重问题",
                    message=detail_msg,
                    suggestion=f"请立即检查{check_name}相关数据，共发现 {result.get('abnormal_count', 0)} 条异常记录",
                    source="每日巡检"
                )
            elif result["status"] == "warning":
                alert_count["warning"] += 1

                # 生成详细的警告信息
                detail_msg = result["message"]
                if check_name == "数据完整性" and "missing_count" in result:
                    detail_msg += f"\n缺失率：{result.get('missing_rate', 0)}%"
                elif check_name == "数据时效性" and "hours_since_last" in result:
                    detail_msg += f"\n已过时间：{result.get('hours_since_last', 0)} 小时"

                self.add_alert(
                    level="warning",
                    title=f"{check_name} - 需关注",
                    message=detail_msg,
                    suggestion=f"建议尽快处理{check_name}问题",
                    source="每日巡检"
                )
            else:
                alert_count["info"] += 1

        summary = f"每日巡检完成：扫描 {len(all_records)} 条记录，{len(concrete_records)} 条混凝土，{len(sand_records)} 条砂石。发现 {alert_count['warning']} 个警告，{alert_count['critical']} 个严重问题"

        patrol_result = self.add_patrol_result("daily", findings, summary)

        return {
            "ok": True,
            "patrol_id": patrol_result["id"],
            "findings": findings,
            "summary": summary,
            "alert_count": alert_count,
            "scanned_records": len(all_records),
            "concrete_count": len(concrete_records),
            "sand_count": len(sand_records)
        }

    def run_quick_patrol(self, users_data: dict) -> dict:
        findings = []

        recent_records = []
        cutoff = time.time() - 30 * 60
        for username, udata in users_data.items():
            for r in udata.get("usage_records", []):
                ts = r.get("timestamp", "")
                try:
                    record_time = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").timestamp()
                    if record_time >= cutoff:
                        r["_username"] = username
                        recent_records.append(r)
                except:
                    pass

        if not recent_records:
            return {
                "ok": True,
                "findings": [],
                "summary": "近30分钟无新检测记录",
                "alert_count": {"info": 0, "warning": 0, "critical": 0}
            }

        alert_count = {"info": 0, "warning": 0, "critical": 0}

        range_check = self.check_data_range(recent_records)
        findings.append({"type": "数据范围检查", "status": range_check["status"], "message": range_check["message"]})
        if range_check["status"] == "critical":
            alert_count["critical"] += 1
        elif range_check["status"] == "warning":
            alert_count["warning"] += 1
        else:
            alert_count["info"] += 1

        freshness_check = self.check_data_freshness(recent_records)
        findings.append({"type": "数据时效性", "status": freshness_check["status"], "message": freshness_check["message"]})
        if freshness_check["status"] != "normal":
            alert_count["warning"] += 1
        else:
            alert_count["info"] += 1

        summary = f"快速巡检完成：扫描 {len(recent_records)} 条新记录"
        if alert_count["critical"] > 0:
            summary += f"，发现 {alert_count['critical']} 个严重问题！"
        elif alert_count["warning"] > 0:
            summary += f"，发现 {alert_count['warning']} 个警告"
        else:
            summary += "，一切正常"

        return {
            "ok": True,
            "findings": findings,
            "summary": summary,
            "alert_count": alert_count,
            "scanned_records": len(recent_records)
        }

    def save_data(self):
        data = {
            "patrol_results": self.patrol_results,
            "alerts": self.alerts,
            "last_patrol_time": self.last_patrol_time,
            "patrol_config": self.patrol_config
        }
        try:
            with open(PATROL_DATA_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[Agent] 保存巡检数据失败: {e}")

    def load_data(self):
        try:
            if os.path.exists(PATROL_DATA_FILE):
                with open(PATROL_DATA_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.patrol_results = data.get("patrol_results", [])
                self.alerts = data.get("alerts", [])
                self.last_patrol_time = data.get("last_patrol_time")
                saved_config = data.get("patrol_config", {})
                if saved_config:
                    self.patrol_config.update(saved_config)
                print(f"[Agent] 已加载 {len(self.patrol_results)} 条巡检记录，{len(self.alerts)} 条预警")
        except Exception as e:
            print(f"[Agent] 加载巡检数据失败: {e}")


class RecognitionAgent(BaseAgent):
    def __init__(self):
        super().__init__("识别专家", "砂石种类识别，图像分类分析", "🔬")


class PredictionAgent(BaseAgent):
    def __init__(self):
        super().__init__("预测专家", "混凝土强度预测，混凝土工作性能预测，因素分析", "📊")


class MixDesignAgent(BaseAgent):
    def __init__(self):
        super().__init__("配比专家", "混凝土配比推荐，成本优化，环保优化", "⚗️")


class ReportAgent(BaseAgent):
    def __init__(self):
        super().__init__("报告生成器", "生成巡检报告、质量分析报告、趋势分析报告", "📝")


def create_agent_system() -> DispatcherAgent:
    dispatcher = DispatcherAgent()

    patrol = PatrolAgent()
    recognition = RecognitionAgent()
    prediction = PredictionAgent()
    mix_design = MixDesignAgent()
    report = ReportAgent()

    dispatcher.register_agent(patrol)
    dispatcher.register_agent(recognition)
    dispatcher.register_agent(prediction)
    dispatcher.register_agent(mix_design)
    dispatcher.register_agent(report)

    patrol.load_data()

    return dispatcher


def log_agent_activity(agent_name: str, action: str, details: dict = None):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        "timestamp": timestamp,
        "agent": agent_name,
        "action": action,
        "details": details
    }
    try:
        with open(AGENT_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    except:
        pass
