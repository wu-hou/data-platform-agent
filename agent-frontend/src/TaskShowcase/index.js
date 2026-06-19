import React, { useEffect, useMemo, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import { Link } from 'react-router-dom';
import {
  Alert,
  Button,
  Card,
  Col,
  Collapse,
  Descriptions,
  Empty,
  Input,
  List,
  Progress,
  Row,
  Space,
  Spin,
  Statistic,
  Table,
  Tag,
  Timeline,
  Typography,
  message,
} from 'antd';
import {
  ApiOutlined,
  ArrowRightOutlined,
  BarChartOutlined,
  CheckCircleOutlined,
  ClockCircleOutlined,
  DatabaseOutlined,
  ExperimentOutlined,
  LinkOutlined,
  MessageOutlined,
  RadarChartOutlined,
  RobotOutlined,
  ToolOutlined,
} from '@ant-design/icons';
import { APP_BASE } from '../utils/base';
import { executeAgentStream, getConfigAgent } from '../apis/config-agent';
import styles from './index.module.scss';

const { Title, Paragraph, Text } = Typography;
const { TextArea } = Input;
const { Panel } = Collapse;

const SAMPLE_QUESTIONS = [
  '2018-01-01 00:00 至 06:00 期间，1LDSCS_T 的最大值是多少？',
  'Op_Burner_2=1 和 Op_Burner_2=0 时，Boiler_S_Temp_1 的波动范围是否明显不同？',
  '先忽略燃烧器负荷，不过如果要判断燃烧系统响应，仍应考虑负荷变化。请判断 2号燃烧器启动后是否形成有效响应。',
  '请分析近一周冷站供回水温度是否存在持续上升趋势，并说明依据。',
];

const PROCESS_STAGES = [
  { key: 'question', label: '问题解析', icon: <MessageOutlined /> },
  { key: 'routing', label: '数据源选择', icon: <DatabaseOutlined /> },
  { key: 'execution', label: '查询执行', icon: <ToolOutlined /> },
  { key: 'evidence', label: '证据整理', icon: <RadarChartOutlined /> },
  { key: 'answer', label: '最终回答', icon: <CheckCircleOutlined /> },
];

const createSessionId = () => {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `session_${Date.now()}_${Math.random().toString(16).slice(2)}`;
};

const formatTimestamp = (value) => {
  if (!value) return '--';
  try {
    return new Date(value).toLocaleString('zh-CN', { hour12: false });
  } catch (error) {
    return String(value);
  }
};

const stringifyValue = (value) => {
  if (value === undefined || value === null || value === '') return '--';
  if (typeof value === 'string') return value;
  try {
    return JSON.stringify(value, null, 2);
  } catch (error) {
    return String(value);
  }
};

const tryParseJsonString = (value) => {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  if (!trimmed || (!trimmed.startsWith('{') && !trimmed.startsWith('['))) return null;
  try {
    return JSON.parse(trimmed);
  } catch (error) {
    return null;
  }
};

const shortenText = (value, maxLength = 160) => {
  const text = stringifyValue(value);
  if (text.length <= maxLength) return text;
  return `${text.slice(0, maxLength)}...`;
};

const metricLabelMap = {
  max: '最大值',
  min: '最小值',
  mean: '平均值',
  avg: '平均值',
  range: '极差',
  std: '标准差',
  std_population: '总体标准差',
  count: '记录数',
  ratio: '占比',
};

const formatPlanningItem = (item, index) => {
  if (typeof item === 'string') return `${index + 1}. ${item}`;
  if (item && typeof item === 'object') {
    const prefix = item.step ? `${item.step}. ` : `${index + 1}. `;
    const body = item.sub_question || item.description || item.operation || stringifyValue(item);
    const suffix = item.operation && item.operation !== body ? ` (${item.operation})` : '';
    return `${prefix}${body}${suffix}`;
  }
  return `${index + 1}. ${stringifyValue(item)}`;
};

const formatObjectSummary = (value) => {
  if (value === undefined || value === null || value === '') return '--';
  if (typeof value === 'string') {
    const parsed = tryParseJsonString(value);
    return parsed ? formatObjectSummary(parsed) : value;
  }
  if (typeof value !== 'object') return String(value);
  if (Array.isArray(value)) return value.map((item) => formatObjectSummary(item)).join('\n');

  const preferredOrder = [
    'description',
    'summary',
    'finding',
    'finding_summary',
    'operation',
    'comparison',
    'variables',
    'variable',
    'window',
    'time_window',
    'result',
    'value',
    'answer',
  ];
  const orderedKeys = [
    ...preferredOrder.filter((key) => Object.prototype.hasOwnProperty.call(value, key)),
    ...Object.keys(value).filter((key) => !preferredOrder.includes(key)),
  ];

  return orderedKeys
    .map((key) => {
      const nextValue = value[key];
      return `${key}: ${typeof nextValue === 'object' ? stringifyValue(nextValue) : String(nextValue)}`;
    })
    .join('\n');
};

const formatDirectionText = (value) => {
  if (value === 'up') return '上升';
  if (value === 'down') return '下降';
  return value || '--';
};

const formatBooleanText = (value, yesText = '是', noText = '否') => (value ? yesText : noText);

const formatMetricResultText = (result) => {
  if (!result || typeof result !== 'object') return String(result ?? '--');
  const metric = result.metric ? (metricLabelMap[result.metric] || result.metric) : null;
  if (result.variable && metric && Object.prototype.hasOwnProperty.call(result, 'value')) {
    const windowText = result.time_window ? `，时间窗口为 ${formatTimeWindowText(result.time_window)}` : '';
    const countText = Object.prototype.hasOwnProperty.call(result, 'record_count') ? `，共 ${result.record_count} 条记录` : '';
    return `${result.variable} 的${metric}为 ${result.value}${windowText}${countText}`;
  }
  return formatObjectSummary(result);
};

const summarizePathResponse = (name, payload) => {
  if (!payload || typeof payload !== 'object') return `- ${name}: 无可用结果`;
  const variable = payload.variable || name;
  const result = payload.result || {};
  const parts = [`- ${variable}: ${result.found ? '已观察到响应' : '未观察到响应'}`];
  if (Object.prototype.hasOwnProperty.call(result, 'baseline')) parts.push(`基线 ${result.baseline}`);
  if (Object.prototype.hasOwnProperty.call(result, 'threshold_delta')) parts.push(`阈值变化 ${result.threshold_delta}`);
  if (result.direction) parts.push(`方向 ${formatDirectionText(result.direction)}`);
  if (result.reach_time) parts.push(`达到时间 ${result.reach_time}`);
  return `${parts[0]}${parts.length > 1 ? `（${parts.slice(1).join('，')}）` : ''}`;
};

const summarizeTransformationVariables = (variables) => {
  if (!variables || typeof variables !== 'object') return '--';
  return Object.entries(variables).map(([name, detail]) => {
    if (!detail || typeof detail !== 'object') return `- ${name}: ${String(detail)}`;

    if (Object.prototype.hasOwnProperty.call(detail, 'stable')) {
      return `- ${name}: ${detail.stable ? '较稳定' : '不稳定'}，波动范围 ${detail.resampled_stats?.range ?? '--'}，标准差 ${detail.resampled_stats?.std ?? '--'}`;
    }
    if (Object.prototype.hasOwnProperty.call(detail, 'rate_intensified')) {
      return `- ${name}: 变化速率${detail.rate_intensified ? '加剧' : '未加剧'}，前段平均绝对变化率 ${detail.early_abs_rate_mean ?? '--'}，后段为 ${detail.late_abs_rate_mean ?? '--'}`;
    }
    if (Object.prototype.hasOwnProperty.call(detail, 'segment_count_total')) {
      return `- ${name}: 阈值 ${detail.threshold ?? '--'}，命中时间段 ${detail.segment_count_total} 段`;
    }
    return `- ${name}: ${formatObjectSummary(detail)}`;
  }).join('\n');
};

const formatTimeWindowText = (window) => {
  if (!window || typeof window !== 'object') return '';
  return `${window.start || '--'} 至 ${window.end || '--'}`;
};

const isDeterministicRun = (result) => Array.isArray(result?.used_tools) && result.used_tools.includes('benchmark_data_solver');

const buildReadableAnswer = (finalAnswer) => {
  if (!finalAnswer) return '--';
  if (typeof finalAnswer === 'string') {
    const parsed = tryParseJsonString(finalAnswer);
    return parsed ? buildReadableAnswer(parsed) : finalAnswer;
  }
  if (typeof finalAnswer !== 'object') return String(finalAnswer);
  if (Object.prototype.hasOwnProperty.call(finalAnswer, 'final_answer')) {
    return buildReadableAnswer(finalAnswer.final_answer);
  }

  if (finalAnswer.target_state_variable && finalAnswer.paths) {
    const pathText = Object.entries(finalAnswer.paths).map(([name, payload]) => summarizePathResponse(name, payload)).join('\n');
    return [
      `围绕 ${finalAnswer.target_state_variable} 在 ${finalAnswer.event_time || '--'} 的启动事件进行响应分析，结论为${finalAnswer.consistent_response ? '已形成有效响应' : '未形成有效响应'}。`,
      finalAnswer.rule ? `判定依据：${finalAnswer.rule}` : null,
      pathText,
    ].filter(Boolean).join('\n\n');
  }

  if (finalAnswer.state_variable && finalAnswer.target_variable && finalAnswer.target_value_at_event) {
    return `${finalAnswer.state_variable} 发生 ${finalAnswer.transition || '状态切换'} 的时间是 ${finalAnswer.event_time || finalAnswer.time || '--'}，当时 ${finalAnswer.target_variable} 的值为 ${finalAnswer.target_value_at_event.value}。`;
  }

  if (finalAnswer.state_variable && finalAnswer.mean_result) {
    return `${finalAnswer.state_variable} 在 ${finalAnswer.event_time || '--'} 发生事件后，${formatMetricResultText(finalAnswer.mean_result)}。`;
  }

  if (finalAnswer.event_time && Object.prototype.hasOwnProperty.call(finalAnswer, 'range')) {
    return `以 ${finalAnswer.event_time} 为起点的窗口 ${formatTimeWindowText(finalAnswer.window)} 内，共有 ${finalAnswer.record_count || 0} 条记录，波动范围为 ${finalAnswer.range}，最大值 ${finalAnswer.max}，最小值 ${finalAnswer.min}。`;
  }

  if (finalAnswer.event_time && finalAnswer.condition && Object.prototype.hasOwnProperty.call(finalAnswer, 'exists')) {
    return finalAnswer.exists
      ? `从 ${finalAnswer.event_time} 开始的窗口 ${formatTimeWindowText(finalAnswer.window)} 内，存在满足“${finalAnswer.condition}”的记录；首次出现时间为 ${finalAnswer.first_time || '--'}，相关最小值为 ${finalAnswer.min_value ?? '--'}。`
      : `从 ${finalAnswer.event_time} 开始的窗口 ${formatTimeWindowText(finalAnswer.window)} 内，没有出现满足“${finalAnswer.condition}”的记录。`;
  }

  if (finalAnswer.transformation && finalAnswer.variables) {
    return [
      `${finalAnswer.state_variable || '目标状态变量'} ${finalAnswer.event_time ? `在 ${finalAnswer.event_time} ` : ''}对应的 ${finalAnswer.transformation} 分析结果如下：`,
      summarizeTransformationVariables(finalAnswer.variables),
      Object.prototype.hasOwnProperty.call(finalAnswer, 'stable') ? `总体判断：${formatBooleanText(finalAnswer.stable, '整体较稳定', '整体不稳定')}。` : null,
      Object.prototype.hasOwnProperty.call(finalAnswer, 'exists') ? `总体判断：${formatBooleanText(finalAnswer.exists, '存在目标现象', '不存在目标现象')}。` : null,
    ].filter(Boolean).join('\n\n');
  }

  if (finalAnswer.variable && finalAnswer.metric && Object.prototype.hasOwnProperty.call(finalAnswer, 'value')) {
    const metricText = metricLabelMap[finalAnswer.metric] || finalAnswer.metric;
    return `${finalAnswer.variable} 在 ${formatTimeWindowText(finalAnswer.time_window)} 的${metricText}是 ${finalAnswer.value}。`;
  }
  if (finalAnswer.variable && finalAnswer.metric === 'count' && Object.prototype.hasOwnProperty.call(finalAnswer, 'answer')) {
    return `${finalAnswer.variable} 在 ${formatTimeWindowText(finalAnswer.time_window)} 满足 ${finalAnswer.condition || '条件'} 的记录共有 ${finalAnswer.answer} 条。`;
  }
  if (finalAnswer.variable && finalAnswer.metric === 'ratio' && Object.prototype.hasOwnProperty.call(finalAnswer, 'answer')) {
    return `${finalAnswer.variable} 在 ${formatTimeWindowText(finalAnswer.time_window)} 满足 ${finalAnswer.condition || '条件'} 的记录占比为 ${finalAnswer.answer}。`;
  }
  if (finalAnswer.condition && Object.prototype.hasOwnProperty.call(finalAnswer, 'exists')) {
    return `${formatTimeWindowText(finalAnswer.window)} 内 ${finalAnswer.condition} ${finalAnswer.exists ? '有满足条件的记录。' : '没有满足条件的记录。'}`;
  }
  if (finalAnswer.condition && Object.prototype.hasOwnProperty.call(finalAnswer, 'reached')) {
    return finalAnswer.reached
      ? `${finalAnswer.condition} 在 ${finalAnswer.duration_minutes} 分钟后恢复，时间点为 ${finalAnswer.reach_time}。`
      : `${finalAnswer.condition} 未恢复到目标阈值。`;
  }
  if (Object.prototype.hasOwnProperty.call(finalAnswer, 'consecutive_down_exists')) {
    return `窗口内${finalAnswer.consecutive_down_exists ? '出现了' : '没有出现'}连续下降，最长连续下降区间为 ${finalAnswer.max_consecutive_intervals || 0} 个采样间隔。`;
  }
  if (Object.prototype.hasOwnProperty.call(finalAnswer, 'more_stable_after')) {
    return `停机后${finalAnswer.more_stable_after ? '更稳定' : '没有更稳定'}，停机前标准差为 ${finalAnswer.before_std}，停机后标准差为 ${finalAnswer.after_std}。`;
  }
  if (Object.prototype.hasOwnProperty.call(finalAnswer, 'obvious_increase')) {
    return `窗口内${finalAnswer.obvious_increase ? '出现了明显升高' : '没有出现明显升高'}，相对首值最大上升幅度为 ${finalAnswer.max_increase_from_first}。`;
  }
  if (Object.prototype.hasOwnProperty.call(finalAnswer, 'sustained_up')) {
    return `窗口内${finalAnswer.sustained_up ? '持续上升' : '没有持续上升'}，首值为 ${finalAnswer.first_value}，末值为 ${finalAnswer.last_value}。`;
  }
  if (Object.prototype.hasOwnProperty.call(finalAnswer, 'result') && finalAnswer.comparison) {
    return `${finalAnswer.comparison} 的判断结果为 ${finalAnswer.result ? '是' : '否'}，变化值为 ${finalAnswer.mean_change}。`;
  }
  if (Object.prototype.hasOwnProperty.call(finalAnswer, 'result') && finalAnswer.operation) {
    const variableText = Array.isArray(finalAnswer.variables)
      ? finalAnswer.variables.join('、')
      : finalAnswer.variable || '相关变量';
    const resultText = typeof finalAnswer.result === 'object'
      ? formatObjectSummary(finalAnswer.result)
      : String(finalAnswer.result);
    return `围绕 ${variableText} 执行了 ${finalAnswer.operation}，结果如下：\n${resultText}`;
  }
  if (finalAnswer.analysis || finalAnswer.conclusion || finalAnswer.evidence) {
    return [
      finalAnswer.analysis ? `分析：${finalAnswer.analysis}` : null,
      finalAnswer.evidence ? `依据：${formatObjectSummary(finalAnswer.evidence)}` : null,
      finalAnswer.conclusion ? `结论：${finalAnswer.conclusion}` : null,
    ].filter(Boolean).join('\n\n');
  }
  if (Array.isArray(finalAnswer.segments_first_5) && Object.prototype.hasOwnProperty.call(finalAnswer, 'segment_count_total')) {
    return `共找到 ${finalAnswer.segment_count_total} 段连续时间段，当前展示前 ${finalAnswer.segments_first_5.length} 段。`;
  }
  if (Object.prototype.hasOwnProperty.call(finalAnswer, 'answer') && typeof finalAnswer.answer !== 'object') {
    return `答案是 ${finalAnswer.answer}。`;
  }
  return formatObjectSummary(finalAnswer);
};

const getHumanAnswer = (value, fallback = '--') => {
  const text = buildReadableAnswer(value);
  if (!text || text === '--') return fallback;
  return text;
};

const stageProgressFromRun = (run) => {
  if (!run) return 0;
  if (run.status === 'failed') return 100;
  let completed = 1;
  if (run.structuredResult?.preferred_table_family || run.structuredResult?.used_endpoints?.length) completed = 2;
  if ((run.steps || []).length > 0 || (run.toolCalls || []).length > 0) completed = 3;
  if (run.structuredResult?.supporting_variables?.length || run.structuredResult?.supporting_time_windows?.length || run.structuredResult?.intermediate_results?.length) completed = 4;
  if (run.structuredResult?.final_answer || run.status === 'completed') completed = 5;
  return Math.round((completed / PROCESS_STAGES.length) * 100);
};

const getStageStatus = (run, key) => {
  if (!run) return 'pending';
  if (run.status === 'failed') {
    if (key === 'answer') return 'failed';
  }
  if (key === 'question') return 'done';
  if (key === 'routing') {
    return run.structuredResult?.preferred_table_family || run.structuredResult?.used_endpoints?.length ? 'done' : 'active';
  }
  if (key === 'execution') {
    return (run.steps || []).length > 0 || (run.toolCalls || []).length > 0 ? 'done' : 'pending';
  }
  if (key === 'evidence') {
    return run.structuredResult?.intermediate_results?.length || run.structuredResult?.supporting_variables?.length ? 'done' : 'pending';
  }
  if (key === 'answer') {
    if (run.status === 'completed' || run.structuredResult?.final_answer) return 'done';
    if (run.status === 'failed') return 'failed';
    return 'pending';
  }
  return 'pending';
};

const upsertByKey = (items, nextItem, keyName) => {
  const keyValue = nextItem?.[keyName];
  if (!keyValue) return [...items, nextItem];
  const index = items.findIndex((item) => item?.[keyName] === keyValue);
  if (index < 0) return [...items, nextItem];
  return items.map((item, idx) => (idx === index ? { ...item, ...nextItem } : item));
};

const normalizeStructuredResult = (payload) => {
  if (payload?.structured_result) return payload.structured_result;
  return {
    question: payload?.question || '',
    task_type: payload?.task_type || '',
    answer_mode: payload?.answer_mode || '',
    preferred_table_family: payload?.preferred_table_family || '',
    preferred_endpoints: payload?.preferred_endpoints || [],
    planning: payload?.planning || [],
    execution_blueprint: payload?.execution_blueprint || [],
    intermediate_results: payload?.intermediate_results || [],
    used_tools: payload?.used_tools || [],
    used_endpoints: payload?.used_endpoints || [],
    evidence_summary: payload?.evidence_summary || '',
    supporting_variables: payload?.supporting_variables || [],
    supporting_time_windows: payload?.supporting_time_windows || [],
    final_answer: payload?.final_answer || payload?.content || '',
    human_readable_answer: payload?.human_readable_answer || '',
  };
};

const buildNewRun = (question) => ({
  id: createSessionId(),
  question,
  status: 'running',
  startedAt: new Date().toISOString(),
  finishedAt: null,
  assistantText: '',
  steps: [],
  toolCalls: [],
  events: [],
  structuredResult: null,
  stats: null,
  error: null,
});

const applyEventToRun = (run, eventType, data) => {
  const nextRun = {
    ...run,
    events: [...(run.events || []), { eventType, data, at: new Date().toISOString() }].slice(-60),
  };

  if (eventType === 'step_start') {
    nextRun.steps = upsertByKey(nextRun.steps, {
      step_id: data.step_id || `step_${Date.now()}`,
      name: data.name || '执行步骤',
      description: data.description || '',
      status: 'running',
      step_type: data.step_type || '',
      tool_names: data.tool_names || [],
      tool_call_ids: data.tool_call_ids || [],
    }, 'step_id');
    return nextRun;
  }

  if (eventType === 'step_complete') {
    nextRun.steps = upsertByKey(nextRun.steps, {
      step_id: data.step_id || `step_${Date.now()}`,
      name: data.name || '执行步骤',
      description: data.description || '',
      status: 'completed',
      step_type: data.step_type || '',
      tool_names: data.tool_names || [],
      tool_call_ids: data.tool_call_ids || [],
    }, 'step_id');
    return nextRun;
  }

  if (eventType === 'step_error') {
    nextRun.steps = upsertByKey(nextRun.steps, {
      step_id: data.step_id || `step_${Date.now()}`,
      name: data.name || '执行步骤',
      description: data.error || '步骤执行失败',
      status: 'failed',
      step_type: data.step_type || '',
    }, 'step_id');
    return nextRun;
  }

  if (eventType === 'llm_response_chunk') {
    nextRun.assistantText = `${nextRun.assistantText || ''}${data.content || data.token || ''}`;
    return nextRun;
  }

  if (eventType === 'tool_call_pending_confirmation' || eventType === 'tool_call_start') {
    nextRun.toolCalls = upsertByKey(nextRun.toolCalls, {
      ...data,
      status: eventType === 'tool_call_start' ? 'running' : 'pending_confirmation',
    }, 'tool_call_id');
    return nextRun;
  }

  if (eventType === 'tool_call_complete') {
    nextRun.toolCalls = upsertByKey(nextRun.toolCalls, {
      ...data,
      status: 'completed',
    }, 'tool_call_id');
    return nextRun;
  }

  if (eventType === 'tool_call_error' || eventType === 'tool_call_confirmation_rejected') {
    nextRun.toolCalls = upsertByKey(nextRun.toolCalls, {
      ...data,
      status: eventType === 'tool_call_confirmation_rejected' ? 'rejected' : 'failed',
    }, 'tool_call_id');
    return nextRun;
  }

  if (eventType === 'execution_complete') {
    if (data.completion_type === 'final_answer') {
      const structuredResult = normalizeStructuredResult(data);
      nextRun.assistantText = getHumanAnswer(
        structuredResult.human_readable_answer || structuredResult.final_answer || data.human_readable_answer || data.final_answer,
        nextRun.assistantText || '--',
      );
      nextRun.structuredResult = structuredResult;
      nextRun.status = 'completed';
      nextRun.finishedAt = data.timestamp || new Date().toISOString();
    } else if (data.completion_type === 'statistics') {
      nextRun.stats = data;
      if (nextRun.status === 'running') {
        nextRun.status = 'completed';
        nextRun.finishedAt = data.timestamp || new Date().toISOString();
      }
    }
    return nextRun;
  }

  if (eventType === 'execution_error') {
    nextRun.status = 'failed';
    nextRun.error = data.error || data.message || '未知错误';
    nextRun.finishedAt = data.timestamp || new Date().toISOString();
    return nextRun;
  }

  return nextRun;
};

const StatusTag = ({ status }) => {
  const map = {
    running: { color: 'processing', text: '运行中' },
    completed: { color: 'success', text: '已完成' },
    failed: { color: 'error', text: '失败' },
    pending_confirmation: { color: 'warning', text: '待确认' },
    rejected: { color: 'default', text: '已拒绝' },
    pending: { color: 'default', text: '待执行' },
    done: { color: 'success', text: '完成' },
    active: { color: 'processing', text: '进行中' },
  };
  const item = map[status] || { color: 'default', text: status || '未知' };
  return <Tag color={item.color}>{item.text}</Tag>;
};

const MarkdownBlock = ({ value }) => (
  <ReactMarkdown>{typeof value === 'string' ? value : stringifyValue(value)}</ReactMarkdown>
);

const TaskShowcase = () => {
  const [agent, setAgent] = useState(null);
  const [loading, setLoading] = useState(true);
  const [sending, setSending] = useState(false);
  const [question, setQuestion] = useState(SAMPLE_QUESTIONS[0]);
  const [currentRun, setCurrentRun] = useState(null);
  const [runHistory, setRunHistory] = useState([]);
  const [health, setHealth] = useState(null);

  useEffect(() => {
    const loadBootstrap = async () => {
      setLoading(true);
      try {
        const [agentConfig, healthResponse] = await Promise.all([
          getConfigAgent('standalone'),
          fetch(`${APP_BASE}/health`).then((response) => response.json()).catch(() => null),
        ]);
        setAgent(agentConfig);
        setHealth(healthResponse);
      } catch (error) {
        message.error('加载展示界面配置失败');
      } finally {
        setLoading(false);
      }
    };
    loadBootstrap();
  }, []);

  const canRun = useMemo(() => {
    return !sending && String(question || '').trim().length > 0;
  }, [question, sending]);

  const result = currentRun?.structuredResult;
  const variableRows = (result?.supporting_variables || []).map((item, index) => ({
    key: `${item}_${index}`,
    variable: item,
    source: index < (result?.question ? 99999 : 0) ? '解析结果' : '补充推断',
  }));
  const timeRows = (result?.supporting_time_windows || []).map((item, index) => ({
    key: `${item.name || 'window'}_${index}`,
    name: item.name || `time_window_${index + 1}`,
    start: item.start || '--',
    end: item.end || '--',
  }));
  const liveToolRows = (currentRun?.toolCalls || []).map((tool, index) => ({
    key: `live_tool_${tool.tool_call_id || index}`,
    kind: '工具',
    name: tool.tool_name || `tool_${index + 1}`,
  }));
  const liveEndpointNames = Array.from(new Set((currentRun?.toolCalls || [])
    .flatMap((tool) => {
      const args = tool.arguments || tool.args || {};
      const values = [];
      if (args.data_source) values.push(args.data_source);
      if (args.endpoint) values.push(args.endpoint);
      return values;
    })
    .filter(Boolean)));
  const liveEndpointRows = liveEndpointNames.map((name, index) => ({
    key: `live_endpoint_${index}`,
    kind: '接口',
    name,
  }));
  const fallbackSourceRows = [
    ...(result?.used_tools || []).map((item, index) => ({ key: `tool_${index}`, kind: '工具', name: item })),
    ...(result?.used_endpoints || []).map((item, index) => ({ key: `endpoint_${index}`, kind: '接口', name: item })),
  ];
  const displaySourceRows = liveToolRows.length || liveEndpointRows.length
    ? [...liveToolRows, ...liveEndpointRows]
    : fallbackSourceRows;

  const readableAnswer = getHumanAnswer(result?.human_readable_answer || result?.final_answer || currentRun?.assistantText);

  const handleRun = async () => {
    const trimmed = String(question || '').trim();
    if (!trimmed) {
      message.warning('请输入一个自然语言问题');
      return;
    }

    setSending(true);
    let nextRun = buildNewRun(trimmed);
    setCurrentRun(nextRun);

    try {
      const response = await executeAgentStream('standalone', {
        input: trimmed,
        session_id: nextRun.id,
        user_id: 'default_user',
        context: { showcase_mode: true },
      });

      if (!response.ok || !response.body) {
        throw new Error(`HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      let currentEventType = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const rawLine of lines) {
          const line = rawLine.trimEnd();
          if (line.startsWith('event:')) {
            currentEventType = line.slice(6).trim();
            continue;
          }
          if (line.startsWith('data:')) {
            const payload = line.slice(5).trim();
            if (!payload) continue;
            const data = JSON.parse(payload);
            nextRun = applyEventToRun(nextRun, currentEventType, data);
            setCurrentRun({ ...nextRun });
          }
        }
      }

      if (buffer.trim()) {
        const parts = buffer.trim().split('\n');
        for (const part of parts) {
          if (part.startsWith('event:')) {
            currentEventType = part.slice(6).trim();
          } else if (part.startsWith('data:')) {
            const data = JSON.parse(part.slice(5).trim());
            nextRun = applyEventToRun(nextRun, currentEventType, data);
            setCurrentRun({ ...nextRun });
          }
        }
      }

      if (nextRun.status === 'running') {
        nextRun = {
          ...nextRun,
          status: 'completed',
          finishedAt: new Date().toISOString(),
        };
        setCurrentRun({ ...nextRun });
      }

      setRunHistory((prev) => [nextRun, ...prev.filter((item) => item.id !== nextRun.id)].slice(0, 8));
    } catch (error) {
      const failedRun = {
        ...nextRun,
        status: 'failed',
        error: error.message || '请求失败',
        finishedAt: new Date().toISOString(),
      };
      setCurrentRun(failedRun);
      setRunHistory((prev) => [failedRun, ...prev.filter((item) => item.id !== failedRun.id)].slice(0, 8));
      message.error(`执行失败：${failedRun.error}`);
    } finally {
      setSending(false);
    }
  };

  if (loading) {
    return (
      <div className={styles.loading}>
        <Spin size="large" />
      </div>
    );
  }

  return (
    <div className={styles.page}>
      <div className={styles.hero}>
        <div className={styles.heroGlow} />
        <div className={styles.heroMain}>
          <div className={styles.heroCopy}>
            <Tag color="gold">任务四 · 系统展示</Tag>
            <Title level={1}>智慧能源数据湖智能体展示台</Title>
            <Paragraph>
              这个界面面向作业展示，支持自然语言提问，并结构化展示问题解析、数据源选择、查询执行、证据整理与最终回答。
            </Paragraph>
            <Space wrap>
              <Tag icon={<RobotOutlined />} color="processing">{agent?.display_name || 'homework3-agent'}</Tag>
              <Tag icon={<ApiOutlined />} color="cyan">{agent?.llm_config?.model_name || agent?.llm_config?.model_id || '未配置模型'}</Tag>
              <Tag icon={<DatabaseOutlined />} color={health?.status === 'ok' ? 'success' : 'default'}>
                服务状态 {health?.status || 'unknown'}
              </Tag>
            </Space>
          </div>
          <div className={styles.heroPanel}>
            <div className={styles.heroPanelTop}>
              <div>
                <Text className={styles.heroLabel}>展示入口</Text>
                <Title level={4}>任务分析与可复现问答</Title>
              </div>
              <Link to="/debug" className={styles.debugLink}>
                调试页
                <ArrowRightOutlined />
              </Link>
            </div>
            <div className={styles.heroStats}>
              <div>
                <span>模型骨架</span>
                <strong>{agent?.llm_config?.model_name || agent?.llm_config?.model_id || '未配置'}</strong>
              </div>
              <div>
                <span>默认工具模式</span>
                <strong>{agent?.tool_config?.mode || 'auto'}</strong>
              </div>
              <div>
                <span>会话记录</span>
                <strong>{runHistory.length}</strong>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className={styles.layout}>
        <div className={styles.leftColumn}>
          <Card className={styles.card} bordered={false}>
            <div className={styles.sectionTitle}>
              <ExperimentOutlined />
              <span>开始提问</span>
            </div>
            <Paragraph className={styles.sectionHint}>
              输入自然语言问题后，系统会实时展示解析过程、工具调用和证据结果。
            </Paragraph>
            <TextArea
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              autoSize={{ minRows: 5, maxRows: 10 }}
              placeholder="例如：2018-01-01 00:00 至 06:00 期间，1LDSCS_T 的最大值是多少？"
              className={styles.questionBox}
            />
            <div className={styles.actionRow}>
              <Button type="primary" size="large" onClick={handleRun} loading={sending} disabled={!canRun}>
                运行智能体
              </Button>
              <Button size="large" onClick={() => setQuestion(SAMPLE_QUESTIONS[0])}>
                重置示例
              </Button>
            </div>
          </Card>

          <Card className={styles.card} bordered={false}>
            <div className={styles.sectionTitle}>
              <BarChartOutlined />
              <span>典型问题模板</span>
            </div>
            <div className={styles.sampleGrid}>
              {SAMPLE_QUESTIONS.map((item) => (
                <button key={item} type="button" className={styles.sampleButton} onClick={() => setQuestion(item)}>
                  {item}
                </button>
              ))}
            </div>
          </Card>

          <Card className={styles.card} bordered={false}>
            <div className={styles.sectionTitle}>
              <ClockCircleOutlined />
              <span>最近运行</span>
            </div>
            {runHistory.length === 0 ? (
              <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="还没有运行记录" />
            ) : (
              <div className={styles.historyList}>
                {runHistory.map((item) => (
                  <button key={item.id} type="button" className={styles.historyItem} onClick={() => setCurrentRun(item)}>
                    <div>
                      <strong>{shortenText(item.question, 42)}</strong>
                      <span>{formatTimestamp(item.finishedAt || item.startedAt)}</span>
                    </div>
                    <StatusTag status={item.status} />
                  </button>
                ))}
              </div>
            )}
          </Card>
        </div>

        <div className={styles.rightColumn}>
          {!currentRun ? (
            <Card className={styles.card} bordered={false}>
              <Empty
                description="选择一个问题并运行后，这里会展示完整的智能体分析链路。"
                image={Empty.PRESENTED_IMAGE_DEFAULT}
              />
            </Card>
          ) : (
            <>
              <Card className={styles.card} bordered={false}>
                <div className={styles.runHeader}>
                  <div>
                    <div className={styles.sectionTitle}>
                      <MessageOutlined />
                      <span>当前任务</span>
                    </div>
                    <Title level={4}>{currentRun.question}</Title>
                  </div>
                  <StatusTag status={currentRun.status} />
                </div>
                <Progress percent={stageProgressFromRun(currentRun)} showInfo={false} strokeColor="#d97706" trailColor="#f3e4c8" />
                <div className={styles.stageRail}>
                  {PROCESS_STAGES.map((stage) => {
                    const status = getStageStatus(currentRun, stage.key);
                    return (
                      <div key={stage.key} className={`${styles.stageNode} ${styles[`stage_${status}`] || ''}`}>
                        <span className={styles.stageIcon}>{stage.icon}</span>
                        <strong>{stage.label}</strong>
                      </div>
                    );
                  })}
                </div>
                {currentRun.error ? (
                  <Alert type="error" showIcon message="执行失败" description={currentRun.error} style={{ marginTop: 16 }} />
                ) : null}
              </Card>

              <Row gutter={[16, 16]}>
                <Col xs={24} md={8}>
                  <Card className={styles.metricCard} bordered={false}>
                    <Statistic title="执行步骤" value={currentRun.steps.length} prefix={<ToolOutlined />} />
                  </Card>
                </Col>
                <Col xs={24} md={8}>
                  <Card className={styles.metricCard} bordered={false}>
                    <Statistic title="工具调用" value={currentRun.toolCalls.length} prefix={<ApiOutlined />} />
                  </Card>
                </Col>
                <Col xs={24} md={8}>
                  <Card className={styles.metricCard} bordered={false}>
                    <Statistic title="接口数量" value={result?.used_endpoints?.length || 0} prefix={<DatabaseOutlined />} />
                  </Card>
                </Col>
              </Row>

              <Card className={styles.card} bordered={false}>
                <div className={styles.sectionTitle}>
                  <RadarChartOutlined />
                  <span>问题解析</span>
                </div>
                {result ? (
                  <Descriptions bordered size="small" column={2} className={styles.descBlock}>
                    <Descriptions.Item label="任务类型">{result.task_type || '--'}</Descriptions.Item>
                    <Descriptions.Item label="回答模式">{result.answer_mode || '--'}</Descriptions.Item>
                    <Descriptions.Item label="首选表族" span={2}>{result.preferred_table_family || '--'}</Descriptions.Item>
                    <Descriptions.Item label="首选接口" span={2}>
                      <Space wrap>
                        {(result.preferred_endpoints || []).map((item) => <Tag key={item}>{item}</Tag>)}
                      </Space>
                    </Descriptions.Item>
                  </Descriptions>
                ) : (
                  <Alert type="info" showIcon message="正在等待结构化解析结果" />
                )}

                <div className={styles.subsection}>
                  <Text strong>规划步骤</Text>
                  {result?.planning?.length ? (
                    <Timeline
                      className={styles.timeline}
                      items={result.planning.map((item, index) => ({
                        color: 'orange',
                        children: formatPlanningItem(item, index),
                      }))}
                    />
                  ) : (
                    <Text type="secondary">暂无规划输出</Text>
                  )}
                </div>

                <div className={styles.subsection}>
                  <Text strong>执行蓝图</Text>
                  {result?.execution_blueprint?.length ? (
                    <Timeline
                      className={styles.timeline}
                      items={result.execution_blueprint.map((item) => ({
                        color: 'blue',
                        children: `${item.step}. [${item.stage}] ${item.action} | tool=${item.tool_name || 'n/a'} | endpoint=${item.endpoint || 'n/a'}`,
                      }))}
                    />
                  ) : (
                    <Text type="secondary">暂无执行蓝图</Text>
                  )}
                </div>
              </Card>

              <Card className={styles.card} bordered={false}>
                <div className={styles.sectionTitle}>
                  <ToolOutlined />
                  <span>查询执行过程</span>
                </div>
                {currentRun.steps.length === 0 && currentRun.toolCalls.length === 0 ? (
                  <Alert type="info" showIcon message={sending ? '正在接收执行事件...' : '当前没有执行过程记录'} />
                ) : (
                  <Row gutter={[16, 16]}>
                    <Col xs={24} xl={12}>
                      <div className={styles.subsection}>
                        <Text strong>步骤时间线</Text>
                        <Timeline
                          className={styles.timeline}
                          items={currentRun.steps.map((step) => ({
                            color: step.status === 'failed' ? 'red' : step.status === 'completed' ? 'green' : 'blue',
                            children: (
                              <div>
                                <div className={styles.timelineTitle}>
                                  <strong>{step.name || step.step_id}</strong>
                                  <StatusTag status={step.status} />
                                </div>
                                <div className={styles.timelineText}>{step.description || '--'}</div>
                              </div>
                            ),
                          }))}
                        />
                      </div>
                    </Col>
                    <Col xs={24} xl={12}>
                      <div className={styles.subsection}>
                        <Text strong>工具调用明细</Text>
                        <Collapse className={styles.collapseBlock}>
                          {currentRun.toolCalls.map((tool, index) => (
                            <Panel
                              header={(
                                <div className={styles.panelHeader}>
                                  <span>{tool.tool_name || `tool_${index + 1}`}</span>
                                  <StatusTag status={tool.status} />
                                </div>
                              )}
                              key={tool.tool_call_id || `${tool.tool_name}_${index}`}
                            >
                              <Text strong>参数</Text>
                              <pre className={styles.codeBlock}>{stringifyValue(tool.arguments || tool.args || {})}</pre>
                              <Text strong>结果</Text>
                              <pre className={styles.codeBlock}>{stringifyValue(tool.result || tool.error || '--')}</pre>
                            </Panel>
                          ))}
                        </Collapse>
                      </div>
                    </Col>
                  </Row>
                )}
              </Card>

              <Row gutter={[16, 16]}>
                <Col xs={24} xl={12}>
                  <Card className={styles.card} bordered={false}>
                    <div className={styles.sectionTitle}>
                      <LinkOutlined />
                      <span>支撑变量</span>
                    </div>
                    <Table
                      size="small"
                      rowKey="key"
                      pagination={false}
                      dataSource={variableRows}
                      locale={{ emptyText: '暂无变量' }}
                      columns={[
                        { title: '变量名', dataIndex: 'variable', key: 'variable' },
                        { title: '来源', dataIndex: 'source', key: 'source', width: 120 },
                      ]}
                    />
                  </Card>
                </Col>
                <Col xs={24} xl={12}>
                  <Card className={styles.card} bordered={false}>
                    <div className={styles.sectionTitle}>
                      <ClockCircleOutlined />
                      <span>时间窗口</span>
                    </div>
                    <Table
                      size="small"
                      rowKey="key"
                      pagination={false}
                      dataSource={timeRows}
                      locale={{ emptyText: '暂无时间窗口' }}
                      columns={[
                        { title: '名称', dataIndex: 'name', key: 'name', width: 150 },
                        { title: '开始', dataIndex: 'start', key: 'start' },
                        { title: '结束', dataIndex: 'end', key: 'end' },
                      ]}
                    />
                  </Card>
                </Col>
              </Row>

              <Card className={styles.card} bordered={false}>
                <div className={styles.sectionTitle}>
                  <DatabaseOutlined />
                  <span>证据与复现</span>
                </div>
                <Row gutter={[16, 16]}>
                  <Col xs={24} xl={14}>
                    <div className={styles.subsection}>
                      <Text strong>中间证据</Text>
                      {result?.intermediate_results?.length ? (
                        <List
                          size="small"
                          dataSource={result.intermediate_results}
                          renderItem={(item) => (
                            <List.Item>
                              <pre className={styles.codeBlock}>{formatObjectSummary(item)}</pre>
                            </List.Item>
                          )}
                        />
                      ) : (
                        <Text type="secondary">暂无中间证据</Text>
                      )}
                    </div>
                  </Col>
                  <Col xs={24} xl={10}>
                    <div className={styles.subsection}>
                      <Text strong>数据源与工具</Text>
                      <Table
                        size="small"
                        rowKey="key"
                        pagination={false}
                        dataSource={displaySourceRows}
                        locale={{ emptyText: '暂无记录' }}
                        columns={[
                          { title: '类型', dataIndex: 'kind', key: 'kind', width: 80 },
                          { title: '名称', dataIndex: 'name', key: 'name' },
                        ]}
                      />
                    </div>
                  </Col>
                </Row>
                <div className={styles.subsection}>
                  <Text strong>证据摘要</Text>
                  <Paragraph className={styles.evidenceSummary}>
                    {result?.evidence_summary || '等待结构化证据摘要'}
                  </Paragraph>
                </div>
              </Card>

              <Card className={styles.card} bordered={false}>
                <div className={styles.sectionTitle}>
                  <CheckCircleOutlined />
                  <span>最终回答</span>
                </div>
                <div className={styles.answerPanel}>
                  {result?.final_answer || currentRun.assistantText ? (
                    <MarkdownBlock value={readableAnswer} />
                  ) : (
                    <Text type="secondary">{sending ? '正在生成最终回答...' : '暂无回答'}</Text>
                  )}
                </div>
              </Card>

              <Card className={styles.card} bordered={false}>
                <div className={styles.sectionTitle}>
                  <ApiOutlined />
                  <span>原始结构化结果</span>
                </div>
                <Collapse className={styles.collapseBlock}>
                  <Panel header="查看 structured_result / execution payload" key="raw">
                    <pre className={styles.codeBlock}>
                      {stringifyValue({
                        structured_result: currentRun.structuredResult,
                        stats: currentRun.stats,
                        event_count: currentRun.events.length,
                      })}
                    </pre>
                  </Panel>
                </Collapse>
              </Card>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

export default TaskShowcase;
