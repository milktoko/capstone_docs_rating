"""Set the web login password, asked twice without showing it. Only its scrypt hash is saved (var/password).

    ./run.sh password                        (or: uv run python scripts/set_password.py)

Press Enter without typing to get a random one, shown once on this screen. The running app reads the hash on every
login check, so the new password works at once and logs everyone out.
"""
import getpass
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.auth import MAX_LENGTH, MIN_LENGTH, PASSWORD_FILE, save_password  # noqa: E402


def ask():
    while True:
        password = getpass.getpass(f'새 로그인 비밀번호({MIN_LENGTH}자 이상, 화면에 안 보입니다. 그냥 Enter: 무작위로 만들기): ').strip()
        if not password:
            password = secrets.token_urlsafe(15)  # 20 characters
            print(f'새 비밀번호: {password}\n이 화면에서 한 번만 보여 줍니다. 안전한 곳에 적어 두세요(서버에는 해시만 남습니다).')
            return password
        if not MIN_LENGTH <= len(password) <= MAX_LENGTH:
            print(f'{len(password)}자입니다. {MIN_LENGTH}~{MAX_LENGTH}자로 정해 주세요.')
        elif getpass.getpass('한 번 더 입력: ').strip() != password:
            print('두 번 입력한 것이 다릅니다. 다시 정해 주세요.')
        else:
            return password


if __name__ == '__main__':
    try:
        password = ask()
    except (KeyboardInterrupt, EOFError):
        sys.exit('\n비밀번호를 바꾸지 않았습니다.')
    save_password(password)
    print(f'저장했습니다({PASSWORD_FILE}, 해시만). 켜져 있는 앱에도 바로 적용되고, 로그인해 있던 사람은 모두 로그아웃됩니다.')
