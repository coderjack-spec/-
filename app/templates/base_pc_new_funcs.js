    function openAIChat() {
      if (aiChatOpen) return;
      aiChatOpen = true;

      const panel = document.getElementById('ai-chat-panel');
      const mainContent = document.querySelector('.main-content');
      panel.classList.add('open');
      if (mainContent) mainContent.classList.add('with-ai-panel');

      updateAIModelSelect();

      const messagesDiv = document.getElementById('ai-chat-messages');
      if (messagesDiv && messagesDiv.children.length === 0) {
        showWelcomeMessage();
      }

      setTimeout(() => { document.getElementById('ai-input')?.focus(); }, 400);
    }

    function closeAIChat() {
      aiChatOpen = false;
      const panel = document.getElementById('ai-chat-panel');
      const mainContent = document.querySelector('.main-content');
      if (panel) panel.classList.remove('open');
      if (mainContent) mainContent.classList.remove('with-ai-panel');
    }

    function showWelcomeMessage() {
      const messagesDiv = document.getElementById('ai-chat-messages');
      if (!messagesDiv) return;
      const pageContext = detectCurrentPage();
      messagesDiv.innerHTML = `
        <div style="display: flex; gap: 10px; align-items: flex-start;">
          <div style="width: 30px; height: 30px; background: linear-gradient(135deg, #D4A853 0%, #8B7355 100%); border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">
            <span style="color: white; font-size: 13px; font-weight: bold;">灵</span>
          </div>
          <div style="background: #FFFFFF; border: 1px solid #F2EDE0; padding: 12px 16px; border-radius: 12px 12px 12px 4px; max-width: 100%; font-size: 13px; color: #2D2518; line-height: 1.7;">
            你好！我是<span style="color: #D4A853; font-weight: 600;">小灵</span>，你的智能助手！<br><br>
            当前页面：<strong>${pageContext.name}</strong>${pageContext.hint ? '<br>' + pageContext.hint : ''}<br><br>
            你可以让我帮你：<br>
            • 📊 分析预测结果<br>
            • ✏️ 帮助填写参数<br>
            • 💡 提供专业建议<br>
            • 📈 查看使用情况
          </div>
        </div>`;
    }

    function detectCurrentPage() {
      const path = window.location.pathname;
      if (path.includes('feature1')) return { name: '砂石识别', hint: '上传砂石图片进行智能识别分类' };
      if (path.includes('feature2')) return { name: '水泥强度预测', hint: '输入水泥成分参数，预测28天抗压强度' };
      if (path.includes('feature3')) return { name: '混凝土强度预测', hint: '输入配合比参数，预测混凝土强度' };
      if (path.includes('production')) return { name: '生产录入', hint: '记录生产数据' };
      if (path.includes('optimize')) return { name: '优化中心', hint: '智能配比优化建议' };
      if (path.includes('admin')) return { name: '管理后台', hint: '系统管理与配置' };
      if (path === '/' || path === '') return { name: '首页', hint: '' };
      return { name: path.split('/').pop() || '未知页面', hint: '' };
    }
