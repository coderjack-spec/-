import codecs

f = r'e:\编程\应用\app\app\templates\base_pc.html'
with codecs.open(f, 'r', 'utf-8') as fh:
    c = fh.read()

# Replace openAIChat function
old1 = """    function openAIChat() {
      if (aiChatOpen) return;
      aiChatOpen = true;
      
      updateAIModelSelect();
      const chatHtml = `"""

new1 = """    function openAIChat() {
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
    }"""

# Replace closeAIChat
old2 = """    function closeAIChat() {
      aiChatOpen = false;
      const modal = document.getElementById('ai-chat-modal');
      if (modal) modal.remove();
    }"""

new2 = """    function closeAIChat() {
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
      messagesDiv.innerHTML = \\`
        <div style="display: flex; gap: 10px; align-items: flex-start;">
          <div style="width: 30px; height: 30px; background: linear-gradient(135deg, #D4A853 0%, #8B7355 100%); border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">
            <span style="color: white; font-size: 13px; font-weight: bold;">灵</span>
          </div>
          <div style="background: #FFFFFF; border: 1px solid #F2EDE0; padding: 12px 16px; border-radius: 12px 12px 12px 4px; max-width: 100%; font-size: 13px; color: #2D2518; line-height: 1.7;">
            你好！我是<span style="color: #D4A853; font-weight: 600;">小灵</span>，你的智能助手！<br><br>
            当前页面：<strong>${pageContext.name}</strong>${pageContext.hint ? '<br>' + pageContext.hint : ''}<br><br>
            你可以让我帮你：<br>
            &#8226; 📊 分析预测结果<br>
            &#8226; ✏️ 帮助填写参数<br>
            &#8226; 💡 提供专业建议<br>
            &#8226; 📈 查看使用情况
          </div>
        </div>\\`;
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
    }"""

count = 0
if old1 in c:
    c = c.replace(old1, new1, 1)
    count += 1
    print('OK: openAIChat replaced')
else:
    print('FAIL: openAIChat pattern not found')

if old2 in c:
    c = c.replace(old2, new2, 1)
    count += 1
    print('OK: closeAIChat replaced')
else:
    print('FAIL: closeAIChat pattern not found')

if count > 0:
    with codecs.open(f, 'w', 'utf-8') as fh:
        fh.write(c)
    print(f'Done! {count} replacements made')
else:
    print('No replacements made')
