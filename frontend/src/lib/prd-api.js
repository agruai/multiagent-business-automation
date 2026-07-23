/**
 * API client for PRD compliance endpoints (/api/prd/*)
 */

import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

const client = axios.create({
  baseURL: `${API_BASE_URL}/api/prd`,
  timeout: 60000,
  headers: {
    'Content-Type': 'application/json',
  },
});

client.interceptors.request.use((config) => {
  const token = localStorage.getItem('authToken');
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

class PRDApiService {
  // HITL
  async getPendingApprovals() {
    const response = await client.get('/hitl/pending-approvals');
    return response.data;
  }

  async handleApproval(approvalId, action, feedback) {
    const response = await client.post('/hitl/approve', {
      approval_id: approvalId,
      action,
      feedback,
    });
    return response.data;
  }

  async getWorkflowStatus(threadId) {
    const response = await client.get(`/hitl/workflow-status/${threadId}`);
    return response.data;
  }

  // Instagram compliance
  async sendCompliantDM(conversationId, userId, message, messageType = 'auto_response') {
    const response = await client.post('/instagram/send-compliant-dm', {
      conversation_id: conversationId,
      user_id: userId,
      message,
      message_type: messageType,
    });
    return response.data;
  }

  async getComplianceStatus(conversationId) {
    const response = await client.get(`/instagram/compliance-status/${conversationId}`);
    return response.data;
  }

  async getComplianceDashboard() {
    const response = await client.get('/instagram/compliance-dashboard');
    return response.data;
  }

  // HubSpot CRM
  async createContact(contactData) {
    const response = await client.post('/hubspot/create-contact', contactData);
    return response.data;
  }

  async getContact(contactId) {
    const response = await client.get(`/hubspot/contact/${contactId}`);
    return response.data;
  }

  async getContactHealth(contactId) {
    const response = await client.get(`/hubspot/contact-health/${contactId}`);
    return response.data;
  }

  async createDeal(dealData) {
    const response = await client.post('/hubspot/create-deal', dealData);
    return response.data;
  }

  async getPipelineAnalytics() {
    const response = await client.get('/hubspot/pipeline-analytics');
    return response.data;
  }

  // Qdrant
  async getTenantStats() {
    const response = await client.get('/qdrant/tenant-stats');
    return response.data;
  }

  async getCollectionHealth() {
    const response = await client.get('/qdrant/collection-health');
    return response.data;
  }

  // Queue
  async getQueueMetrics() {
    const response = await client.get('/queue/metrics');
    return response.data;
  }

  // System
  async getSystemHealth() {
    const response = await client.get('/system/health');
    return response.data;
  }
}

const prdApi = new PRDApiService();
export default prdApi;
