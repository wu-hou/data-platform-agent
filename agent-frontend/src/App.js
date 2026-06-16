import React, { useEffect, useMemo, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import {
  ApiOutlined,
  BarChartOutlined,
  BulbOutlined,
  CheckCircleOutlined,
  ClockCircleOutlined,
  CloudServerOutlined,
  CodeOutlined,
  DatabaseOutlined,
  DeploymentUnitOutlined,
  ExperimentOutlined,
  FieldTimeOutlined,
  FileSearchOutlined,
  HistoryOutlined,
  InfoCircleOutlined,
  LineChartOutlined,
  MessageOutlined,
  NodeIndexOutlined,
  RobotOutlined,
  SafetyCertificateOutlined,
  SendOutlined,
  SettingOutlined,
  ThunderboltOutlined,
  WarningOutlined,
} from '@ant-design/icons';
import {
  Alert,
  Button,
  Card,
  Collapse,
  Divider,
  Empty,
  Input,
  Layout,
  Progress,
  Space,
  Spin,
  Statistic,
  Tag,
  Timeline,
  Tooltip,
  Typography,
  message,
} from 'antd';
import { APP_BASE } from './utils/base';

const { Header, Content, Sider } = Layout;
const { Text, Title, Paragraph } = Typography;
const { TextArea } = Input;

const QUICK_PROMPTS = [
  {
    title: '实时状态',
    text: '请调用作业二平台，概览当前智慧能源数据湖有哪些可用数据表和实时监测能力。',
  },
  {
    title: '异常分析',
    text: '请查询最近的异常检测结果，说明异常涉及的设备或主题、可能原因和业务影响。',
  },
  {
    title: '趋势预测',
    text: '请基于预测相关数据，分析未来能源负荷或供应趋势，并给出调度建议。',
  },
  {
    title: '成本解释',
    text: '请结合价格、预测成本和能耗数据，解释当前园区能源成本变化的主要因素。',
  },
];

const CONTEXT_LAYERS = [
  {
    icon: <DatabaseOutlined />,
    title: '表格使用情况',
    detail: '根据作业二数据湖表族、字段语义和 API 路由选择查询入口。',
  },
  {
    icon: <FileSearchOutlined />,
    title: '人工注释',
    detail: '读取 energy_datalake Skill 中的表目录、变量目录和查询手册。',
  },
  {
    icon: <CodeOutlined />,
    title: '代码增强',
    detail: '通过 Homework2PlatformTool 调用真实平台接口，减少凭空解释。',
  },
  {
    icon: <DeploymentUnitOutlined />,
    title: '机构知识',
    detail: '固定注入园区智慧能源网业务背景、数据湖分层和分析目标。',
  },
  {
    icon: <HistoryOutlined />,
    title: '知识-记忆',
    detail: '使用 hierarchical_file 策略沉淀会话经验、长期偏好和历史案例。',
  },
  {
    icon: <FieldTimeOutlined />,
    title: '运行时上下文',
    detail: '把用户问题、会话文件、实时 API 结果和工具观察动态拼入推理上下文。',
  },
];

const LAKE_LAYERS = [
  { name: 'Bronze', desc: '能源站采集原始数据与实时流状态', color: '#7c3aed' },
  { name: 'Silver', desc: '清洗后的测点、设备、价格与主题域数据', color: '#0f766e' },
  { name: 'Gold', desc: '预测、异常检测、成本评估、报表分析结果', color: '#b45309' },
  { name: 'Serving', desc: '前端主题表、业务指标和智能体 API 工具', color: '#2563eb' },
];

const ENDPOINT_LABELS = {
  latest: '实时测点',
  point_hourly: '测点小时序列',
  station_hourly: '站点聚合',
  daily_report: '日报',
  forecast: '负荷预测',
  forecast_cost: '预测成本',
  forecast_evaluation: '预测评估',
  supply_forecast: '供应预测',
  anomalies: '异常检测',
  prices: '价格数据',
  system_status: '系统状态',
  streaming_status: '流处理状态',
  energy_value: '能源价值',
  advice: '调度建议',
  summary: '平台摘要',
  health: '健康检查',
};

const EVENT_LABELS = {
  execution_start: '开始执行',
  step_start: '规划步骤',
  step_complete: '步骤完成',
  llm_call_start: '模型推理',
  llm_response_chunk: '生成回答',
  llm_response: '模型响应',
  tool_call_start: '调用工具',
  tool_call_complete: '工具完成',
  tool_call_error: '工具异常',
  execution_complete: '执行完成',
  execution_error: '执行失败',
};

function createSessionId() {
  if (window.crypto?.randomUUID) return window.crypto.randomUUID();
  return `session-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`${response.status} ${response.statusText}`);
  }
  return response.json();
}

function normalizeEvent(eventType, data) {
  const label = EVENT_LABELS[eventType] || eventType;
  const description =
    data?.tool_name ||
    data?.step_name ||
    data?.name ||
    data?.completion_type ||
    data?.error ||
    data?.final_answer?.slice?.(0, 72) ||
    '';

  return {
    id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
    type: eventType,
    label,
    description,
    status: eventType.includes('error') ? 'error' : eventType.includes('complete') ? 'success' : 'process',
  };
}

function parseSseBuffer(buffer, onEvent) {
  const parts = buffer.split('\n\n');
  const rest = parts.pop() || '';

  parts.forEach((part) => {
    if (!part.trim() || part.startsWith(':')) return;
    const eventLine = part.split('\n').find((line) => line.startsWith('event:'));
    const dataLines = part
      .split('\n')
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.replace(/^data:\s?/, ''));

    const eventType = eventLine?.replace(/^event:\s?/, '').trim() || 'message';
    const dataText = dataLines.join('\n');
    let data = {};
    try {
      data = dataText ? JSON.parse(dataText) : {};
    } catch (error) {
      data = { content: dataText };
    }
    onEvent(eventType, data);
  });

  return rest;
}

function App() {
  const [agentConfig, setAgentConfig] = useState(null);
  const [info, setInfo] = useState(null);
  const [llmSettings, setLlmSettings] = useState(null);
  const [platformOverview, setPlatformOverview] = useState(null);
  const [platformHealth, setPlatformHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content:
        '你好，我是面向园区级智慧能源数据湖的数据智能体。你可以直接问我实时监测、异常检测、预测评估、价格成本或数据湖表结构相关问题。',
    },
  ]);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [trace, setTrace] = useState([]);
  const [sessionId] = useState(createSessionId);
  const endRef = useRef(null);

  useEffect(() => {
    loadDashboard();
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, trace]);

  const loadDashboard = async () => {
    setLoading(true);
    const tasks = [
      fetchJson(`${APP_BASE}/v1/agent/config`).then(setAgentConfig),
      fetchJson(`${APP_BASE}/api/v1/info`).then(setInfo),
      fetchJson(`${APP_BASE}/api/v1/llm/settings`).then(setLlmSettings),
      fetchJson(`${APP_BASE}/api/v1/homework2/platform-overview`).then(setPlatformOverview),
      fetchJson(`${APP_BASE}/api/v1/homework2/endpoints/health`).then(setPlatformHealth),
    ];

    const results = await Promise.allSettled(tasks);
    const failed = results.filter((item) => item.status === 'rejected');
    if (failed.length) {
      message.warning('部分运行状态未能加载，后端或作业二平台可能尚未启动。');
    }
    setLoading(false);
  };

  const tables = useMemo(
    () => platformHealth?.data?.data?.tables || platformHealth?.data?.tables || [],
    [platformHealth]
  );
  const endpointNames = useMemo(
    () => platformOverview?.available_endpoints || [],
    [platformOverview]
  );
  const memoryStrategy = agentConfig?.memory_config?.strategy || '未加载';
  const modelName = agentConfig?.llm_config?.model_name || llmSettings?.model || '未配置';
  const serviceName = info?.service_name || 'homework3-agent';
  const apiKeyReady = Boolean(llmSettings?.api_key);
  const platformOk = Boolean(platformHealth?.success && platformHealth?.data);

  const groupedTables = useMemo(() => {
    const groups = [
      { title: '实时与监测', match: ['latest', 'streaming', 'status', 'hourly'], items: [] },
      { title: '预测与评估', match: ['forecast', 'evaluation'], items: [] },
      { title: '异常与价值', match: ['anomaly', 'advice', 'value', 'cost', 'price'], items: [] },
      { title: '领域与报表', match: ['domain', 'report', 'summary', 'silver'], items: [] },
    ];

    tables.forEach((table) => {
      const lower = String(table).toLowerCase();
      const target = groups.find((group) => group.match.some((keyword) => lower.includes(keyword)));
      (target || groups[groups.length - 1]).items.push(table);
    });

    return groups;
  }, [tables]);

  const handleSseEvent = (eventType, data) => {
    if (eventType !== 'llm_response_chunk') {
      setTrace((prev) => [normalizeEvent(eventType, data), ...prev].slice(0, 18));
    }

    if (eventType === 'llm_response_chunk') {
      const chunk = data?.content || data?.delta || '';
      if (!chunk) return;
      setMessages((prev) => {
        const next = [...prev];
        const last = { ...next[next.length - 1] };
        last.content = `${last.content || ''}${chunk}`;
        next[next.length - 1] = last;
        return next;
      });
    }

    if (eventType === 'llm_response' && data?.content) {
      setMessages((prev) => {
        const next = [...prev];
        const last = { ...next[next.length - 1] };
        if (!last.content) last.content = data.content;
        next[next.length - 1] = last;
        return next;
      });
    }

    if (eventType === 'execution_complete') {
      const finalText = data?.structured_result_text || data?.final_answer || data?.content;
      if (finalText) {
        setMessages((prev) => {
          const next = [...prev];
          const last = { ...next[next.length - 1] };
          if (!last.content || finalText.length > last.content.length) {
            last.content = finalText;
          }
          next[next.length - 1] = last;
          return next;
        });
      }
    }

    if (eventType === 'execution_error') {
      setMessages((prev) => {
        const next = [...prev];
        const last = { ...next[next.length - 1] };
        last.content = `执行失败：${data?.error || '未知错误'}\n\n请检查 LLM API Key、模型配置或作业二平台连接。`;
        next[next.length - 1] = last;
        return next;
      });
    }
  };

  const sendMessage = async (overrideText) => {
    const text = (overrideText || input).trim();
    if (!text || sending) return;

    setInput('');
    setSending(true);
    setTrace([]);
    setMessages((prev) => [
      ...prev,
      { role: 'user', content: text },
      { role: 'assistant', content: '', loading: true },
    ]);

    try {
      const response = await fetch(`${APP_BASE}/v1/agent/execute`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          input: text,
          session_id: sessionId,
          context: {
            frontend: 'homework3-energy-datalake-console',
            homework_goal: '结合第二次作业智慧能源数据湖完成数据发现、查询生成、结果分析和业务解释',
            preferred_outputs: ['数据来源', '查询路径', '结果解释', '业务建议'],
          },
        }),
      });

      if (!response.ok || !response.body) {
        throw new Error(`请求失败：${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        buffer = parseSseBuffer(buffer, handleSseEvent);
      }
    } catch (error) {
      message.error(error.message || '发送失败');
      setMessages((prev) => {
        const next = [...prev];
        const last = { ...next[next.length - 1] };
        last.content = `无法连接智能体后端：${error.message}`;
        next[next.length - 1] = last;
        return next;
      });
    } finally {
      setSending(false);
      setMessages((prev) => {
        const next = [...prev];
        const last = { ...next[next.length - 1] };
        if (last?.role === 'assistant') last.loading = false;
        next[next.length - 1] = last;
        return next;
      });
    }
  };

  const renderMessage = (item, index) => (
    <div key={`${item.role}-${index}`} className={`chat-message ${item.role}`}>
      <div className="chat-avatar">
        {item.role === 'user' ? <MessageOutlined /> : <RobotOutlined />}
      </div>
      <div className="chat-bubble">
        <div className="chat-role">{item.role === 'user' ? '用户问题' : '能源数据智能体'}</div>
        {item.loading && !item.content ? (
          <Space>
            <Spin size="small" />
            <Text type="secondary">正在检索上下文、选择数据源并生成解释...</Text>
          </Space>
        ) : (
          <ReactMarkdown>{item.content}</ReactMarkdown>
        )}
      </div>
    </div>
  );

  if (loading) {
    return (
      <div className="boot-screen">
        <Spin size="large" />
        <Text>正在连接作业三智能体与作业二数据湖...</Text>
      </div>
    );
  }

  return (
    <Layout className="energy-app">
      <Header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <ThunderboltOutlined />
          </div>
          <div>
            <Title level={3}>智慧能源数据湖智能体</Title>
            <Text>面向作业三：自然语言数据发现、查询生成、分析解释与知识-记忆增强</Text>
          </div>
        </div>
        <Space size={10} wrap className="status-strip">
          <Tag icon={<CloudServerOutlined />} color={platformOk ? 'success' : 'warning'}>
            作业二平台{platformOk ? '已连接' : '待检查'}
          </Tag>
          <Tag icon={<CheckCircleOutlined />} color="default">
            {serviceName}
          </Tag>
          <Tag icon={<RobotOutlined />} color={apiKeyReady ? 'processing' : 'warning'}>
            {modelName}
          </Tag>
          <Tag icon={<HistoryOutlined />} color="geekblue">
            {memoryStrategy}
          </Tag>
        </Space>
      </Header>

      {!apiKeyReady && (
        <Alert
          className="config-warning"
          type="warning"
          showIcon
          message="LLM API Key 尚未配置"
          description="前端可以正常展示，但真正问答需要先在后端 .env 或模型设置接口中填入 LLM_API_KEY。"
        />
      )}

      <Layout className="app-shell">
        <Sider width={320} className="left-rail">
          <Card className="panel" title={<Space><DatabaseOutlined />数据湖分层</Space>}>
            <div className="lake-layers">
              {LAKE_LAYERS.map((layer) => (
                <div className="lake-layer" key={layer.name}>
                  <span style={{ background: layer.color }} />
                  <div>
                    <strong>{layer.name}</strong>
                    <Text>{layer.desc}</Text>
                  </div>
                </div>
              ))}
            </div>
          </Card>

          <Card className="panel" title={<Space><NodeIndexOutlined />多层上下文机制</Space>}>
            <div className="context-list">
              {CONTEXT_LAYERS.map((layer) => (
                <Tooltip title={layer.detail} placement="right" key={layer.title}>
                  <div className="context-item">
                    <span>{layer.icon}</span>
                    <div>
                      <strong>{layer.title}</strong>
                      <Text>{layer.detail}</Text>
                    </div>
                  </div>
                </Tooltip>
              ))}
            </div>
          </Card>

          <Card className="panel" title={<Space><SafetyCertificateOutlined />答辩展示点</Space>}>
            <div className="demo-points">
              <Tag color="blue">自然语言查询</Tag>
              <Tag color="cyan">真实 API 调用</Tag>
              <Tag color="purple">知识层检索</Tag>
              <Tag color="volcano">异常解释</Tag>
              <Tag color="green">预测与建议</Tag>
              <Tag color="gold">记忆沉淀</Tag>
            </div>
          </Card>
        </Sider>

        <Content className="main-stage">
          <section className="overview-grid">
            <Card className="metric-card">
              <Statistic title="作业二数据表" value={tables.length} prefix={<DatabaseOutlined />} />
              <Progress percent={platformOk ? 100 : 32} showInfo={false} status={platformOk ? 'success' : 'active'} />
            </Card>
            <Card className="metric-card">
              <Statistic title="可用 API 入口" value={endpointNames.length} prefix={<ApiOutlined />} />
              <Text type="secondary">覆盖监测、预测、异常、价格、报表等主题</Text>
            </Card>
            <Card className="metric-card">
              <Statistic title="上下文层数" value={6} prefix={<BulbOutlined />} />
              <Text type="secondary">表格、注释、代码、机构知识、记忆、运行时</Text>
            </Card>
            <Card className="metric-card">
              <Statistic title="当前会话" value="运行中" prefix={<ClockCircleOutlined />} />
              <Text type="secondary">{sessionId.slice(0, 8)}</Text>
            </Card>
          </section>

          <section className="workbench">
            <Card
              className="chat-card"
              title={<Space><RobotOutlined />能源数据智能体问答</Space>}
              extra={<Button icon={<SettingOutlined />} onClick={loadDashboard}>刷新状态</Button>}
            >
              <div className="prompt-grid">
                {QUICK_PROMPTS.map((prompt) => (
                  <button key={prompt.title} type="button" onClick={() => sendMessage(prompt.text)}>
                    <strong>{prompt.title}</strong>
                    <span>{prompt.text}</span>
                  </button>
                ))}
              </div>

              <div className="chat-window">
                {messages.map(renderMessage)}
                <div ref={endRef} />
              </div>

              <div className="composer">
                <TextArea
                  value={input}
                  onChange={(event) => setInput(event.target.value)}
                  placeholder="例如：查询最近异常检测结果，并解释对园区能源调度的影响"
                  autoSize={{ minRows: 1, maxRows: 5 }}
                  onPressEnter={(event) => {
                    if (!event.shiftKey) {
                      event.preventDefault();
                      sendMessage();
                    }
                  }}
                />
                <Button type="primary" icon={<SendOutlined />} loading={sending} onClick={() => sendMessage()}>
                  发送
                </Button>
              </div>
            </Card>

            <Card className="trace-card" title={<Space><ExperimentOutlined />推理与工具轨迹</Space>}>
              {trace.length ? (
                <Timeline
                  items={trace.map((item) => ({
                    color: item.status === 'error' ? 'red' : item.status === 'success' ? 'green' : 'blue',
                    children: (
                      <div className="trace-item">
                        <strong>{item.label}</strong>
                        {item.description && <Text>{item.description}</Text>}
                      </div>
                    ),
                  }))}
                />
              ) : (
                <Empty description="发送问题后会显示模型推理、工具调用和执行结果" image={Empty.PRESENTED_IMAGE_SIMPLE} />
              )}
            </Card>
          </section>
        </Content>

        <Sider width={360} className="right-rail">
          <Card className="panel" title={<Space><CloudServerOutlined />作业二平台连接</Space>}>
            <Space direction="vertical" size={12} className="full">
              <Alert
                type={platformOk ? 'success' : 'warning'}
                showIcon
                message={platformOk ? '远程智慧能源平台可用' : '未获取到远程平台健康状态'}
                description={platformOverview?.base_url || '请检查 HOMEWORK2_PLATFORM_BASE_URL'}
              />
              <Collapse
                size="small"
                items={[
                  {
                    key: 'tables',
                    label: `数据表族 (${tables.length})`,
                    children: groupedTables.map((group) => (
                      <div className="table-group" key={group.title}>
                        <strong>{group.title}</strong>
                        <div>
                          {group.items.length ? (
                            group.items.map((table) => <Tag key={table}>{table}</Tag>)
                          ) : (
                            <Text type="secondary">暂无匹配表</Text>
                          )}
                        </div>
                      </div>
                    )),
                  },
                  {
                    key: 'apis',
                    label: `智能体可调用 API (${endpointNames.length})`,
                    children: (
                      <div className="api-tags">
                        {endpointNames.map((name) => (
                          <Tag key={name} icon={<ApiOutlined />}>
                            {ENDPOINT_LABELS[name] || name}
                          </Tag>
                        ))}
                      </div>
                    ),
                  },
                ]}
              />
            </Space>
          </Card>

          <Card className="panel" title={<Space><LineChartOutlined />课程任务覆盖</Space>}>
            <div className="coverage-list">
              <div><CheckCircleOutlined /> 数据发现：展示表族、API 和变量语义入口</div>
              <div><CheckCircleOutlined /> 查询生成：智能体根据问题选择平台 API</div>
              <div><CheckCircleOutlined /> 结果分析：把实时结果整理成趋势、异常和成本解释</div>
              <div><CheckCircleOutlined /> 业务解释：围绕园区能源调度、预测和告警给建议</div>
              <div><CheckCircleOutlined /> 知识-记忆：显示 hierarchical_file 多层记忆策略</div>
            </div>
          </Card>

          <Card className="panel" title={<Space><BarChartOutlined />推荐演示问题</Space>}>
            <div className="scenario-list">
              {[
                '最近 24 小时哪个测点波动最大？',
                '当前平台有哪些异常检测结果？',
                '未来负荷预测对采购成本有什么影响？',
                '请解释 latest、forecast、price 表之间的业务关系。',
                '基于日报生成一段给运维负责人的摘要。',
              ].map((item) => (
                <button key={item} type="button" onClick={() => sendMessage(item)}>
                  <InfoCircleOutlined />
                  <span>{item}</span>
                </button>
              ))}
            </div>
          </Card>

          <Divider />
          <Paragraph className="footnote">
            <WarningOutlined /> 这个前端把模板从“通用调试台”改成“作业三数据智能体控制台”，重点服务说明文档和答辩演示。
          </Paragraph>
        </Sider>
      </Layout>
    </Layout>
  );
}

export default App;
