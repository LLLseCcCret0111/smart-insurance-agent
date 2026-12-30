import { useState } from 'react';
import { LockOutlined, UserOutlined, MailOutlined } from '@ant-design/icons';
import { Alert, Form, Input, Modal } from 'antd';
import { login, register } from './api';
import type { AuthSession } from './types';

interface AuthModalProps {
  open: boolean;
  onCancel: () => void;
  onSuccess: (session: AuthSession) => void;
}
interface AuthFormValues {
  username: string;
  password: string;
  email?: string;
  confirmPassword?: string;
}

export function AuthModal({ open, onCancel, onSuccess }: AuthModalProps) {
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [form] = Form.useForm<AuthFormValues>();
  const registering = mode === 'register';

  async function submit(values: AuthFormValues) {
    setLoading(true);
    setError(null);
    try {
      const session = registering
        ? await register(values.username.trim(), (values.email ?? '').trim(), values.password)
        : await login(values.username.trim(), values.password);
      onSuccess(session);
      form.resetFields();
      setMode('login');
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '请求失败，请稍后重试');
    } finally {
      setLoading(false);
    }
  }

  function switchMode() {
    setMode(registering ? 'login' : 'register');
    setError(null);
    form.resetFields();
  }

  return (
    <Modal open={open} title={null} footer={null} width={420} onCancel={onCancel}
      destroyOnHidden centered>
      <div className="auth-modal__header">
        <h2>{registering ? '创建安心保账户' : '欢迎来到安心保'}</h2>
        <p>{registering ? '注册后即可使用智能顾问服务' : '登录后可使用智能顾问服务'}</p>
      </div>
      {error && <Alert type="error" message={error} showIcon style={{ marginBottom: 16 }} />}
      <Form<AuthFormValues> form={form} layout="vertical" onFinish={submit}
        requiredMark={false} preserve={false}>
        <Form.Item label="用户名" name="username" rules={registering ? [
          { required: true, message: '请输入用户名' },
          { pattern: /^[a-zA-Z0-9_]{3,32}$/, message: '用户名需为 3 至 32 位字母、数字或下划线' },
        ] : [{ required: true, message: '请输入用户名' }]}>
          <Input prefix={<UserOutlined />} size="large" autoComplete="username" placeholder="请输入用户名" />
        </Form.Item>
        {registering && (
          <Form.Item label="邮箱" name="email" rules={[
            { required: true, message: '请输入邮箱' }, { type: 'email', message: '请输入有效邮箱' },
          ]}>
            <Input prefix={<MailOutlined />} size="large" autoComplete="email" placeholder="请输入邮箱" maxLength={254} />
          </Form.Item>
        )}
        <Form.Item label="密码" name="password" rules={[
          { required: true, message: '请输入密码' },
          ...(registering ? [{ min: 8, message: '密码至少需要 8 位' }] : []),
        ]}>
          <Input.Password prefix={<LockOutlined />} size="large" maxLength={128}
            autoComplete={registering ? 'new-password' : 'current-password'} placeholder="请输入密码" />
        </Form.Item>
        {registering && (
          <Form.Item label="确认密码" name="confirmPassword" dependencies={['password']} rules={[
            { required: true, message: '请再次输入密码' },
            ({ getFieldValue }) => ({
              validator(_, value) {
                return !value || getFieldValue('password') === value
                  ? Promise.resolve() : Promise.reject(new Error('两次密码输入不一致'));
              },
            }),
          ]}>
            <Input.Password prefix={<LockOutlined />} size="large" maxLength={128} autoComplete="new-password" />
          </Form.Item>
        )}
        <button className="auth-submit" type="submit" disabled={loading}>
          {loading ? '处理中…' : registering ? '注册' : '登录'}
        </button>
        <div style={{ textAlign: 'center', marginTop: 12 }}>
          <button type="button" className="auth-switch" onClick={switchMode} disabled={loading}>
            {registering ? '已有账户？去登录' : '没有账户？立即注册'}
          </button>
        </div>
      </Form>
    </Modal>
  );
}

