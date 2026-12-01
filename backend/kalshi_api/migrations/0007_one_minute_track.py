from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('kalshi_api', '0006_live_trading'),
    ]

    operations = [
        migrations.CreateModel(
            name='AutoTradeRun1m',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('slot', models.CharField(max_length=32, unique=True)),
                ('ran_at', models.DateTimeField(auto_now_add=True)),
                ('status', models.CharField(max_length=8)),
                ('message', models.TextField(blank=True)),
                ('forecast_mean', models.FloatField(blank=True, null=True)),
                ('trades_count', models.IntegerField(default=0)),
            ],
        ),
        migrations.CreateModel(
            name='OneMinuteBotConfig',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('alerts_enabled', models.BooleanField(default=True)),
                ('updated_at', models.DateTimeField(auto_now=True)),
            ],
        ),
    ]
